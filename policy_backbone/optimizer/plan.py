"""Compile an explicitly bound GPU dataflow region into one asynchronous chain.

Backend adapters own graph construction and binding; this compiler owns ordering,
host transfer placement, and validation. CPU computation is outside this region.
Names are diagnostic identifiers and never select an optimization.
"""
from ctypes import c_void_p, sizeof
from dataclasses import dataclass, field
from numbers import Integral
from typing import Sequence


_POINTER_MAX = (1 << (8 * sizeof(c_void_p))) - 1


def _integer(value, minimum=0):
    return isinstance(value, Integral) and not isinstance(value, bool) and minimum <= value <= _POINTER_MAX


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _overlap(a_start, a_bytes, b_start, b_bytes):
    return int(a_start) < int(b_start) + int(b_bytes) and int(b_start) < int(a_start) + int(a_bytes)


def _validate_bindings(buffers):
    """Reject hidden dependencies; read-only host inputs may share storage.

    A Buffer is one logical storage range. In-place execution uses that same
    Buffer in a stage's reads and writes, never two aliased Buffer descriptors.
    Disjoint views of one allocation are supported, including adjacent slices.
    Backend owners still attest that graph accesses fit the declared ranges.
    """
    for b in buffers:
        if not _integer(b.device, 1) or not _integer(b.nbytes, 1):
            raise ValueError(f'Invalid device binding: {b.name}')
        if b.nbytes > _POINTER_MAX - int(b.device):
            raise ValueError(f'Device address range overflows: {b.name}')
        if any(type(role) is not bool for role in (b.input, b.output, b.persistent)):
            raise ValueError(f'Buffer roles must be boolean: {b.name}')
        if not _integer(b.host):
            raise ValueError(f'Invalid host endpoint: {b.name}')
        if (b.input or b.output) and not b.host:
            raise ValueError(f'Missing pinned host endpoint: {b.name}')
        if b.host and b.nbytes > _POINTER_MAX - int(b.host):
            raise ValueError(f'Host address range overflows: {b.name}')
        if b.input and b.persistent:
            raise ValueError('A buffer cannot be both an external input and persistent state')

    for i, a in enumerate(buffers):
        for b in buffers[i + 1:]:
            if _overlap(a.device, a.nbytes, b.device, b.nbytes):
                raise ValueError(f'Overlapping device ranges: {a.name}, {b.name}; use one logical Buffer for in-place storage')
    endpoints = [b for b in buffers if b.input or b.output]
    for i, a in enumerate(endpoints):
        for b in endpoints[i + 1:]:
            if (a.output or b.output) and _overlap(a.host, a.nbytes, b.host, b.nbytes):
                raise ValueError(f'Overlapping writable host ranges: {a.name}, {b.name}')
        for b in buffers:
            if _overlap(a.host, a.nbytes, b.device, b.nbytes):
                raise ValueError(f'Overlapping host/device ranges: {a.name}, {b.name}; explicit transfers require separate storage')


@dataclass(frozen=True)
class Buffer:
    name: str
    device: int
    nbytes: int
    host: int = 0
    input: bool = False
    output: bool = False
    persistent: bool = False


@dataclass(frozen=True)
class Stage:
    name: str
    graph: int
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class Region:
    buffers: Sequence[Buffer]
    stages: Sequence[Stage]
    stream: int
    owners: Sequence[object] = field(default_factory=tuple)


def lower(region: Region) -> dict:
    """Validate before loading CUDA, then produce a stable topological order."""
    if not _integer(region.stream, 3) or not region.stages:
        raise ValueError('A non-default owned stream and at least one stage are required')
    if any(not isinstance(b, Buffer) or not _name(b.name) for b in region.buffers):
        raise ValueError('Each buffer needs a nonempty string name')
    if any(not isinstance(s, Stage) or not _name(s.name) for s in region.stages):
        raise ValueError('Each stage needs a nonempty string name')
    buffers = {b.name: b for b in region.buffers}
    stages = {s.name: s for s in region.stages}
    if len(buffers) != len(region.buffers) or len(stages) != len(region.stages):
        raise ValueError('Duplicate buffer or stage name')
    _validate_bindings(list(buffers.values()))
    producer = {}
    for s in stages.values():
        if not _integer(s.graph, 1):
            raise ValueError(f'Backend did not export executable graph: {s.name}')
        for names in (s.reads, s.writes, s.after):
            if not isinstance(names, (tuple, list)) or any(not _name(n) for n in names):
                raise ValueError(f'Stage references must be sequences of names: {s.name}')
            if len(set(names)) != len(names):
                raise ValueError(f'Duplicate stage reference: {s.name}')
        for name in (*s.reads, *s.writes):
            if name not in buffers:
                raise ValueError(f'Unbound tensor {name}')
        for name in s.writes:
            if name in producer:
                raise ValueError(f'Multiple producers for {name}; declare separate logical versions')
            producer[name] = s.name
    deps = {}
    for s in stages.values():
        d = set(s.after)
        if not d <= stages.keys() or s.name in d:
            raise ValueError(f'Invalid explicit dependencies: {s.name}')
        for name in s.reads:
            b = buffers[name]
            if name in producer and producer[name] != s.name:
                d.add(producer[name])
            elif not (b.input or b.persistent):
                raise ValueError(f'Read before initialization: {name}')
        deps[s.name] = d
    for b in buffers.values():
        if b.output and b.name not in producer:
            raise ValueError(f'CPU output has no producer: {b.name}')
    order = []
    pending = list(stages)
    while pending:
        ready = [name for name in pending if deps[name] <= set(order)]
        if not ready:
            raise ValueError('Cyclic GPU dependencies')
        order.extend(ready)
        pending = [name for name in pending if name not in ready]
    reads = {name for s in stages.values() for name in s.reads}
    uploads = [b for b in buffers.values() if b.input and b.name in reads]
    downloads = [b for b in buffers.values() if b.output]
    return dict(stage_order=order,
                input_copies=[(b.device,b.host,b.nbytes) for b in uploads],
                output_copies=[(b.host,b.device,b.nbytes) for b in downloads],
                graphs=[stages[name].graph for name in order],
                optimizations=['stable_buffer_binding','device_resident_intermediates',
                               'continuous_submission','completion_at_host_output'],
                gpu_intermediates=[n for n in producer if not buffers[n].output],
                input_bytes=sum(b.nbytes for b in uploads),
                output_bytes=sum(b.nbytes for b in downloads))


def compile_region(region: Region, *, stage_waits: bool = False):
    from core.runtime import Plan
    description = lower(region)
    plan = Plan(stream=region.stream, input_copies=description['input_copies'],
                graphs=description['graphs'], output_copies=description['output_copies'],
                owners=list(region.owners), stage_waits=stage_waits)
    return plan, {**description, 'diagnostic_stage_waits':stage_waits,
                  'binding_scope':'Backend-owned graphs and pinned buffers in one CUDA execution domain'}
