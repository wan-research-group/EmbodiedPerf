CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -std=c11

hf_sampler: hf_sampler.c
	$(CC) $(CFLAGS) -o $@ $< -lpthread

clean:
	rm -f hf_sampler

.PHONY: clean
