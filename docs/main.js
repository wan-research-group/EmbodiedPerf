/* EmbodiedPerf project page: theme, navigation, reveal, charts, copy buttons. */
(function () {
  "use strict";
  var root = document.documentElement;
  root.classList.add("js");
  var $ = function (sel, el) { return (el || document).querySelector(sel); };
  var $$ = function (sel, el) { return Array.prototype.slice.call((el || document).querySelectorAll(sel)); };
  var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---- theme ---------------------------------------------------------- */
  var themeBtn = $(".theme-btn");
  function currentTheme() {
    var set = root.getAttribute("data-theme");
    if (set === "light" || set === "dark") return set;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) { /* storage may be unavailable */ }
    });
  }

  /* ---- navigation ----------------------------------------------------- */
  var nav = $(".nav");
  var hero = $(".hero");
  var menuBtn = $(".menu-btn");
  if (menuBtn && nav) {
    menuBtn.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
    $$(".nav-links a").forEach(function (a) {
      a.addEventListener("click", function () { nav.classList.remove("open"); menuBtn.setAttribute("aria-expanded", "false"); });
    });
  }
  if ("IntersectionObserver" in window) {
    if (nav && hero) {
      new IntersectionObserver(function (entries) {
        nav.classList.toggle("on-hero", entries[0].isIntersecting);
      }, { rootMargin: "-60px 0px 0px 0px", threshold: 0 }).observe(hero);
    }
    var links = {};
    $$(".nav-links a").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        Object.keys(links).forEach(function (id) { links[id].classList.toggle("active", id === entry.target.id); });
      });
    }, { rootMargin: "-45% 0px -50% 0px", threshold: 0 });
    Object.keys(links).forEach(function (id) { var el = document.getElementById(id); if (el) spy.observe(el); });

    /* ---- reveal on scroll ---------------------------------------------- */
    var seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("in");
        seen.unobserve(entry.target);
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.06 });
    $$(".reveal").forEach(function (el) { seen.observe(el); });
  } else {
    $$(".reveal").forEach(function (el) { el.classList.add("in"); });
  }

  /* ---- charts: one rule switch per demo -------------------------------- */
  var DEMOS = {
    time: {
      max: 4.59,
      states: {
        sim: {
          label: "simulation wall clock",
          rows: { turbovla: [4.59, "4.59×"], fastwam: [1, "1.00×"] },
          verdict: "<b>By simulation wall clock, TurboVLA takes 4.59× as long as Fast-WAM.</b> The clock is counting simulation and rendering, which a robot never pays."
        },
        replay: {
          label: "sim-for-real replay",
          rows: { turbovla: [0.94, "≈0.94×"], fastwam: [1, "1.00×"] },
          verdict: "<b>Under sim-for-real replay, TurboVLA takes about 6% less time than Fast-WAM.</b> Calls are paced by the physical duration of the executed actions."
        }
      }
    },
    energy: {
      max: 27.94,
      states: {
        success: {
          label: "mean over successful episodes",
          rows: { pi05: [5.57, "5.57 kJ"], dm05: [7.27, "7.27 kJ"] },
          verdict: "<b>Averaged over successful episodes, π₀.₅ uses less energy than DM0.5.</b> Failed attempts are left out of the cost."
        },
        attempts: {
          label: "all attempts divided by successes",
          rows: { pi05: [27.94, "27.94 kJ"], dm05: [7.27, "7.27 kJ"] },
          verdict: "<b>With every attempt counted and divided by the successes, π₀.₅ uses more.</b> The runs are the same, and only the aggregation rule changed."
        }
      }
    }
  };

  $$("[data-demo]").forEach(function (figure) {
    var demo = DEMOS[figure.getAttribute("data-demo")];
    if (!demo) return;
    var buttons = $$(".seg button", figure);
    var verdict = $(".verdict", figure);
    function show(state) {
      var data = demo.states[state];
      if (!data) return;
      buttons.forEach(function (b) {
        var on = b.getAttribute("data-state") === state;
        b.setAttribute("aria-checked", on ? "true" : "false");
        b.tabIndex = on ? 0 : -1;
      });
      Object.keys(data.rows).forEach(function (key) {
        var row = $('[data-row="' + key + '"]', figure);
        if (!row) return;
        var bar = $(".bar", row), val = $(".bar-val", row);
        bar.style.setProperty("--f", (data.rows[key][0] / demo.max).toFixed(4));
        bar.setAttribute("data-tip-value", data.rows[key][1]);
        bar.setAttribute("data-tip-note", data.label);
        val.textContent = data.rows[key][1];
      });
      if (verdict) verdict.innerHTML = data.verdict;   /* fixed strings defined above */
    }
    buttons.forEach(function (b, i) {
      b.addEventListener("click", function () { show(b.getAttribute("data-state")); });
      b.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        var next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length];
        next.focus(); show(next.getAttribute("data-state")); e.preventDefault();
      });
    });
  });

  /* ---- tooltip on bars -------------------------------------------------- */
  var tip = document.createElement("div");
  tip.className = "tip"; tip.setAttribute("role", "tooltip");
  var tipValue = document.createElement("b"), tipText = document.createElement("span");
  tip.appendChild(tipValue); tip.appendChild(tipText);
  document.body.appendChild(tip);
  function showTip(bar, x, y) {
    tipValue.textContent = bar.getAttribute("data-tip-value") || "";
    tipText.textContent = (bar.getAttribute("data-tip-name") || "") + (bar.getAttribute("data-tip-note") ? ", " + bar.getAttribute("data-tip-note") : "");
    tip.classList.add("show");
    var w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 14)) + "px";
    tip.style.top = Math.max(8, y - h - 12) + "px";
  }
  $$(".bar-plot").forEach(function (plot) {
    var bar = $(".bar", plot);
    if (!bar) return;
    plot.addEventListener("pointermove", function (e) { showTip(bar, e.clientX, e.clientY); });
    plot.addEventListener("pointerleave", function () { tip.classList.remove("show"); });
    bar.addEventListener("focus", function () { var r = bar.getBoundingClientRect(); showTip(bar, r.left + r.width / 2, r.top); });
    bar.addEventListener("blur", function () { tip.classList.remove("show"); });
  });

  /* ---- copy buttons ----------------------------------------------------- */
  $$(".code").forEach(function (block) {
    var pre = $("pre", block);
    if (!pre || !navigator.clipboard) return;
    var button = document.createElement("button");
    button.type = "button"; button.className = "copy"; button.textContent = "Copy";
    button.addEventListener("click", function () {
      var clone = pre.cloneNode(true);
      $$(".p", clone).forEach(function (n) { n.parentNode.removeChild(n); });
      navigator.clipboard.writeText(clone.textContent.replace(/\n+$/, "")).then(function () {
        button.textContent = "Copied";
        setTimeout(function () { button.textContent = "Copy"; }, 1600);
      });
    });
    block.appendChild(button);
  });

  /* ---- film: six scenes on one stage, played in turn while the stage is on screen ---- */
  (function () {
    var section = $("#film"), card = $("#reelCard"), stage = $("#reelStage"), playBtn = $("#reelPlay");
    var media = $("#tailMedia"), video = $("#tailVideo");
    if (!section || !card || !stage || !playBtn || !media || !video) return;
    var scenes = $$(".scene", stage), tabs = $$(".reel-nav button", stage);
    if (!scenes.length || tabs.length !== scenes.length) return;
    var landing = scenes.indexOf($(".s-landing", stage));

    var CLIP = 10;                                                    /* seconds in the clip */
    var PUSH_FROM = 2.94, PUSH_TO = 3.9, FALLS_AT = 4.44, STANDS_AT = 7.2;   /* moments in the clip */
    var small = window.matchMedia("(max-width: 860px)");
    var wanted = !reduced;           /* whether the film should be running when it is on screen */
    var onScreen = false, index = 0, elapsed = 0, last = 0, frame = 0;
    var clipLoaded = false, clipFailed = false, pendingTime = -1, clipAt = -1, stalled = 0;

    function seconds(i) { return parseFloat(scenes[i].getAttribute("data-seconds")) || 8; }
    function running() { return wanted && onScreen && !document.hidden; }
    function still() { return scenes[index].classList.contains("static"); }
    function pick(name) { return video.getAttribute("data-" + name + (small.matches ? "-sm" : "")); }

    /* the clip of scene two */
    function paintClip(t) {
      media.classList.toggle("is-push", t >= PUSH_FROM && t < PUSH_TO);
      media.classList.toggle("is-fall", t >= FALLS_AT);
      media.classList.toggle("is-up", t >= STANDS_AT);
    }
    function loadClip() {
      if (clipLoaded) return;
      clipLoaded = true;
      video.poster = pick(reduced ? "still" : "poster");
      video.preload = "auto";
      video.src = pick("src");
    }
    function setClipTime(t) {
      if (video.readyState >= 1) { try { video.currentTime = t; } catch (e) { pendingTime = t; } }
      else pendingTime = t;                         /* applied once the metadata arrives */
    }
    function clipGaveUp() {                         /* no playback: hold the end of the clip for the scene's time */
      clipFailed = true;
      video.poster = pick("still");
      setClipTime(CLIP - 0.04); paintClip(CLIP);
    }
    video.addEventListener("loadedmetadata", function () {
      if (pendingTime >= 0) { try { video.currentTime = pendingTime; } catch (e) { /* stays where it is */ } pendingTime = -1; }
    });
    video.addEventListener("error", function () { clipFailed = true; });

    function paintTabs() {
      var p = Math.max(0, Math.min(1, elapsed / seconds(index)));
      tabs.forEach(function (tab, k) {
        tab.firstElementChild.style.setProperty("--p", (k < index ? 100 : k === index ? p * 100 : 0).toFixed(1) + "%");
      });
    }
    function showButton() {
      playBtn.classList.toggle("playing", wanted);
      playBtn.setAttribute("aria-label", wanted ? "Pause" : "Play");
    }
    /* make scene i current: from its start, or (asStill) at rest in its end state */
    function show(i, asStill) {
      index = (i % scenes.length + scenes.length) % scenes.length;
      elapsed = asStill ? seconds(index) : 0;
      scenes.forEach(function (scene, k) {
        scene.classList.remove("on"); scene.classList.remove("static");
        scene.setAttribute("aria-hidden", k === index ? "false" : "true");
      });
      void stage.offsetWidth;                       /* so the scene's animations start over */
      scenes[index].classList.add("on");
      if (asStill) scenes[index].classList.add("static");
      tabs.forEach(function (tab, k) {
        tab.classList.toggle("now", k === index);
        if (k === index) tab.setAttribute("aria-current", "true"); else tab.removeAttribute("aria-current");
      });
      if (index === landing) {
        loadClip(); clipAt = -1; stalled = 0;
        if (asStill || clipFailed) { if (asStill) video.poster = pick("still"); setClipTime(CLIP - 0.04); paintClip(CLIP); }
        else { setClipTime(0); paintClip(0); }
      } else if (!video.paused) {
        video.pause();
      }
      paintTabs();
      update();
    }
    function update() {
      var run = running();
      stage.classList.toggle("is-paused", !run);
      if (index === landing && run && !still() && !clipFailed && !video.ended) {
        if (video.paused) {
          var started = video.play();
          if (started && started.catch) started.catch(function () { if (video.paused && running() && index === landing) clipGaveUp(); });
        }
      } else if (!video.paused) {
        video.pause();
      }
      if (run && !frame) { last = 0; frame = requestAnimationFrame(tick); }
    }
    function tick(now) {
      frame = 0;
      if (!running() || still()) return;
      var dt = last ? Math.min(0.25, (now - last) / 1000) : 0;
      last = now;
      if (index === landing && !clipFailed) {
        if (video.ended) {
          elapsed = Math.max(elapsed, CLIP) + dt;   /* hold on the outcome */
          paintClip(CLIP);
        } else {
          var t = video.currentTime;
          stalled = t === clipAt ? stalled + dt : 0;
          clipAt = t; elapsed = t; paintClip(t);
          if (stalled > 6) clipGaveUp();            /* the clip never arrived */
        }
      } else {
        elapsed += dt;
      }
      paintTabs();
      if (elapsed >= seconds(index)) { show(index + 1); return; }
      frame = requestAnimationFrame(tick);
    }

    playBtn.addEventListener("click", function () {
      wanted = !wanted;
      showButton();
      if (wanted && still()) show(index); else update();
    });
    tabs.forEach(function (tab, k) {
      tab.addEventListener("click", function () { show(k, !wanted); });
      tab.addEventListener("keydown", function (e) {
        if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
        var next = (k + (e.key === "ArrowRight" ? 1 : scenes.length - 1)) % scenes.length;
        tabs[next].focus(); show(next, !wanted); e.preventDefault();
      });
    });
    /* a sideways swipe on the stage moves one scene */
    var touchX = 0, touchY = 0;
    stage.addEventListener("touchstart", function (e) { touchX = e.touches[0].clientX; touchY = e.touches[0].clientY; }, { passive: true });
    stage.addEventListener("touchend", function (e) {
      var dx = e.changedTouches[0].clientX - touchX, dy = e.changedTouches[0].clientY - touchY;
      if (Math.abs(dx) > 48 && Math.abs(dx) > 1.6 * Math.abs(dy)) show(index + (dx < 0 ? 1 : -1), !wanted);
    }, { passive: true });
    document.addEventListener("visibilitychange", update);

    function relayout() {
      if (!clipLoaded) return;
      var t = video.currentTime || 0;
      video.poster = pick(reduced || still() ? "still" : "poster");
      video.src = pick("src");
      setClipTime(t); update();
    }
    if (small.addEventListener) small.addEventListener("change", relayout);
    else if (small.addListener) small.addListener(relayout);

    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) { if (entries[0].isIntersecting) loadClip(); }, { rootMargin: "700px 0px" }).observe(stage);
      new IntersectionObserver(function (entries) { onScreen = entries[0].isIntersecting; update(); }, { threshold: 0.4 }).observe(stage);
    } else {
      loadClip(); onScreen = true;
    }

    /* the card opens from an inset to the full width while the section scrolls in */
    var queued = false;
    function open() {
      queued = false;
      var names = ["--ix", "--iy", "--ir", "--ho"];
      if (reduced || small.matches) { names.forEach(function (n) { card.style.removeProperty(n); }); return; }
      var box = section.getBoundingClientRect(), view = window.innerHeight || 1;
      var p = Math.max(0, Math.min(1, (view - box.top) / (view * 0.8)));
      var e = 1 - Math.pow(1 - p, 3);
      card.style.setProperty("--ix", (8 * (1 - e)).toFixed(2) + "%");
      card.style.setProperty("--iy", (52 * (1 - e)).toFixed(1) + "px");
      card.style.setProperty("--ir", (44 * (1 - e)).toFixed(1) + "px");
      card.style.setProperty("--ho", Math.max(0, Math.min(1, (p - 0.22) / 0.45)).toFixed(3));
    }
    function ask() { if (!queued) { queued = true; requestAnimationFrame(open); } }
    window.addEventListener("scroll", ask, { passive: true });
    window.addEventListener("resize", ask);
    open();

    /* reduced motion: every scene at rest in its end state until Play is pressed */
    showButton();
    show(0, reduced);
  })();
})();
