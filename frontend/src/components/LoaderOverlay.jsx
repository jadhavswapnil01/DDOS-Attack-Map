import React, { useEffect, useRef, useState } from "react";
import "../index.css";
import { useProgress } from "@react-three/drei";

/**
 * Smooth segmented loader:
 * - Random total duration between 5000 and 7000 ms (5-7s)
 * - Random 4..6 parts; each part has its own duration and percent range
 * - Smooth interpolation within each part with easing + small per-frame lerp to avoid jumps
 * - Stage logs emitted when parts finish
 */
function LoaderOverlay({ isInitializing = true }) {
  const { progress: rawProgress } = useProgress?.() ?? { progress: 0 };
  const progressFromHook = typeof rawProgress === "number"
    ? (rawProgress > 1 ? rawProgress : rawProgress * 100)
    : 0;

  const [showLoader, setShowLoader] = useState(true);
  const [fadeOut, setFadeOut] = useState(false);
  const [displayProgress, setDisplayProgress] = useState(0); // actual shown progress (0..100)
  const [stageLogs, setStageLogs] = useState([]);
  const rafRef = useRef(null);
  const startRef = useRef(null);

  // total duration 5..7 sec
  const [totalDuration] = useState(() => 5000 + Math.floor(Math.random() * 2001));

  // TASKS POOL
  const TASK_POOL = [
    "Initializing globe visualization",
    "Preparing particle systems",
    "Connecting to telemetry & ML models",
    "Finalizing DDoS monitoring",
    "Syncing attack streams",
    "Warming comet emitters",
    "Connecting geolocation DB cluster (shard handshake)",
    "Authenticating API keys and rate-limit probes",
    "Prefetching geolocation tiles (vector/CIDR mapping)",
    "Establishing WebSocket telemetry channels",
    "Negotiating TLS and token refresh",
    "Loading ML model candidates (ensemble-v2, fast-net)",
    "Compiling GLSL shaders and caching programs",
    "Warmup: particle emitters and GPU buffers",
    "Hydrating attack animation atlas (sprite sheet)",
    "Resolving DNS for remote telemetry endpoints",
    "Loading WASM codecs for high-performance parsing",
    "Initializing connection pool and health-checks",
    "Selecting ML model (running quick evals)",
    "Loading embedding index for IP reputation",
    "Prefetching country boundary meshes",
    "Applying visualization palettes and color ramps",
    "Building deduplication indexes for stream dedupe",
    "Calibrating threat thresholds (auto-tune)",
    "Verifying API schemas and mapping fields",
    "Populating initial heatmap buckets"
  ];

  // helper: generate a random integer in [a,b]
  const randInt = (a, b) => a + Math.floor(Math.random() * (b - a + 1));

  // choose N parts (4..6), create random percent increments and duration splits summing to totalDuration
  const generateSegments = () => {
    const parts = 4 + Math.floor(Math.random() * 3); // 4..6
    // percent weights (avoid tiny)
    const pweights = Array.from({ length: parts }, () => Math.random() * 0.9 + 0.2);
    const psum = pweights.reduce((a, b) => a + b, 0);
    const percents = pweights.map(w => Math.max(1, Math.round((w / psum) * 100)));
    // adjust sum to 100
    let pTotal = percents.reduce((a, b) => a + b, 0);
    while (pTotal > 100) {
      // subtract 1 from a random index >1
      const idx = Math.floor(Math.random() * parts);
      if (percents[idx] > 1) { percents[idx]--; pTotal--; }
    }
    while (pTotal < 100) {
      const idx = Math.floor(Math.random() * parts);
      percents[idx]++; pTotal++;
    }

    // duration weights
    const dweights = Array.from({ length: parts }, () => Math.random() * 0.9 + 0.2);
    const dsum = dweights.reduce((a, b) => a + b, 0);
    const durations = dweights.map(w => Math.max(200, Math.round((w / dsum) * totalDuration)));
    // adjust durations sum to totalDuration
    let dTotal = durations.reduce((a, b) => a + b, 0);
    if (dTotal !== totalDuration) {
      durations[durations.length - 1] += (totalDuration - dTotal);
    }

    // pick tasks (shuffle pool)
    const shuffled = TASK_POOL.slice().sort(() => Math.random() - 0.5);
    const chosen = shuffled.slice(0, parts);

    // produce segments with start/end percent & ms
    const segments = [];
    let accumulatedPercent = 0;
    let accumulatedMs = 0;
    for (let i = 0; i < parts; i++) {
      const pct = percents[i];
      const dur = durations[i];
      const startPct = accumulatedPercent;
      const endPct = Math.min(100, startPct + pct);
      const startMs = accumulatedMs;
      const endMs = accumulatedMs + dur;
      const detail = generateDetailForTitle(chosen[i]);
      segments.push({
        title: chosen[i],
        detail,
        startPct,
        endPct,
        startMs,
        endMs,
        duration: dur,
        logged: false
      });
      accumulatedPercent = endPct;
      accumulatedMs = endMs;
    }
    // safety: last endPct should be 100
    if (segments.length) segments[segments.length - 1].endPct = 100;
    return segments;
  };

  const generateDetailForTitle = (title) => {
    const map = {
      "Initializing globe visualization": [
        "Loading low-res globe tile; will swap to hi-res when GPU ready.",
        "Indexing country meshes for fast culling."
      ],
      "Preparing particle systems": [
        "Allocating GPU buffers for particle field (12k particles).",
        "Priming emitters & seeding initial velocities."
      ],
      "Connecting to telemetry & ML models": [
        "Handshake to model registry; warming selected weights.",
        "Quick evals to choose best-performing model."
      ],
      "Finalizing DDoS monitoring": [
        "Bootstrapping rule-engine and alert sinks.",
        "Loading presets and calibrating thresholds."
      ],
      "Syncing attack streams": [
        "Opening telemetry subscriptions; verifying offsets.",
        "Replaying last known events for warmup."
      ],
      "Warming comet emitters": [
        "Priming emitter pools and spawning warm-up traces.",
        "Seed positions generated from last snapshot."
      ]
    };
    if (map[title]) return map[title][Math.floor(Math.random() * map[title].length)];
    // generic
    const verbs = ["Handshake", "Prefetch", "Validate", "Authorize", "Compile", "Warmup", "Cache", "Hydrate", "Calibrate", "Index", "Probe", "Verify"];
    const objects = ["API schemas", "DB replicas", "WebSocket channels", "shader cache", "tile server", "ML weights", "WASM parser", "reputation index", "heatmap buckets"];
    return `${verbs[Math.floor(Math.random() * verbs.length)]} ${objects[Math.floor(Math.random() * objects.length)]}.`;
  };

  const [segments] = useState(() => generateSegments());

  // cubic easing out
  const easeOutCubic = (t) => 1 - Math.pow(1 - t, 3);

  useEffect(() => {
    let mounted = true;
    startRef.current = performance.now();
    let lastProgress = 0;

    const step = (now) => {
      if (!mounted) return;
      const elapsed = now - startRef.current;
      // clamp
      const clampedElapsed = Math.max(0, Math.min(totalDuration, elapsed));

      // determine which segment we're in
      const segIndex = segments.findIndex(s => clampedElapsed <= s.endMs);
      let seg = segments[segments.length - 1];
      if (segIndex !== -1) seg = segments[segIndex];

      // compute local t for segment
      const segElapsed = Math.max(0, clampedElapsed - seg.startMs);
      const segT = Math.min(1, seg.duration <= 0 ? 1 : segElapsed / seg.duration);
      const eased = easeOutCubic(segT);
      const segProgress = seg.startPct + (seg.endPct - seg.startPct) * eased;

      // merge with useProgress() but avoid instant jumps:
      // compute desirableTarget = max(segProgress, progressFromHook)
      const desirableTarget = Math.max(segProgress, Math.floor(progressFromHook));
      // small lerp per frame to approach desirableTarget (0.12 factor -> smooth but snappy)
      const smoothed = lastProgress + (desirableTarget - lastProgress) * 0.12;

      // ensure we don't move backward too much
      const finalProgress = Math.max(lastProgress - 0.6, Math.min(100, smoothed));

      // commit to state
      lastProgress = finalProgress;
      setDisplayProgress(Math.round(finalProgress));

      // emit logs when crossing segment boundaries
      for (const s of segments) {
        if (!s.logged && clampedElapsed >= s.endMs - 10) {
          s.logged = true;
          setStageLogs(prev => [
            ...prev,
            { time: new Date().toLocaleTimeString(), title: s.title, detail: s.detail, pct: s.endPct }
          ]);
        }
      }

      if (clampedElapsed < totalDuration) {
        rafRef.current = requestAnimationFrame(step);
      } else {
        // done; small random hold then fade
        const hold = randInt(120, 520);
        setTimeout(() => {
          setFadeOut(true);
          setTimeout(() => setShowLoader(false), 520);
        }, hold);
      }
    };

    rafRef.current = requestAnimationFrame(step);
    return () => {
      mounted = false;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [segments, totalDuration, progressFromHook]);

  if (!showLoader) return null;

  // animation styling tweaks: comet speed scale
  const cometSpeed = Math.max(0.6, 2.5 - (displayProgress / 60)); // faster early, slows later
  const cometScale = 0.9 + (displayProgress / 200); // small growth

  return (
    <div className={`loader-overlay ${fadeOut ? "fade-out" : ""}`} role="status" aria-live="polite">
      <div className="loader-card loader-improved">
        <div className="loader-left">
          <div className="globe-preview">
            <svg className="progress-ring" viewBox="0 0 120 120" aria-hidden>
              <defs>
                <linearGradient id="g1" x1="0%" x2="100%">
                  <stop offset="0%" stopColor="rgba(48, 209, 149, 1)" />
                  <stop offset="100%" stopColor="rgba(0, 122, 255, 1)" />
                </linearGradient>
                <filter id="glow">
                  <feGaussianBlur stdDeviation="6" result="coloredBlur"/>
                  <feMerge>
                    <feMergeNode in="coloredBlur"/>
                    <feMergeNode in="SourceGraphic"/>
                  </feMerge>
                </filter>
              </defs>
              <circle className="ring-bg" cx="60" cy="60" r="48" strokeWidth="10" fill="none" />
              <circle
                className="ring-progress"
                cx="60"
                cy="60"
                r="48"
                strokeWidth="10"
                stroke="url(#g1)"
                strokeLinecap="round"
                fill="none"
                style={{
                  strokeDasharray: 2 * Math.PI * 48,
                  strokeDashoffset: `${2 * Math.PI * 48 * (1 - displayProgress / 100)}`,
                  filter: "url(#glow)",
                }}
              />
              <circle
                className="ring-comet"
                cx="60"
                cy="12"
                r="3.6"
                style={{
                  transformOrigin: "60px 60px",
                  animationDuration: `${cometSpeed}s`
                }}
              />
            </svg>

            <div className="globe-decor">
              {/* css comets with dynamic scale/opacity */}
              <div className="comet comet-1" style={{ transform: `scale(${cometScale})` }} />
              <div className="comet comet-2" style={{ transform: `scale(${0.7 + displayProgress/200})`, opacity: 0.9 - (displayProgress/200) }} />
              <div className="glow-core" style={{ opacity: 0.08 + displayProgress/120 }} />
            </div>

            <div className="progress-text">
              <div className="percent">{displayProgress}%</div>
              <div className="sub">Estimated: {Math.round(totalDuration / 1000 * 10) / 10}s</div>
            </div>
          </div>
        </div>

        <div className="loader-right">
          <div className="loader-title">DDoS Comet — Dashboard Initializing</div>

          <div className="stage-message">
            <strong>
              {stageLogs.length > 0 ? stageLogs[stageLogs.length - 1].title : "Starting systems..."}
            </strong>
            <div className="stage-details">
              {stageLogs.length > 0 ? stageLogs[stageLogs.length - 1].detail : "Preparing visualization & telemetry"}
            </div>
          </div>

          <div className="progress-bar-outer" aria-hidden>
            <div
              className="progress-bar-inner"
              style={{
                width: `${displayProgress}%`,
                boxShadow: `0 8px 28px rgba(0,122,255,${Math.min(0.34, displayProgress/300)})`
              }}
            />
          </div>

          <div className="stage-log">
            {stageLogs.slice(-6).reverse().map((s, i) => (
              <div key={i} className="log-row">
                <span className="log-time">[{s.time}]</span>
                <span className="log-msg">{s.title} — {s.detail} <span style={{ opacity: 0.82 }}>({s.pct}%)</span></span>
              </div>
            ))}
            {stageLogs.length === 0 && (
              <div className="log-row">
                <span className="log-time">--:--:--</span>
                <span className="log-msg">Allocating renderer & buffers</span>
              </div>
            )}
          </div>

          <div className="loader-footer">
            <div className="small-note">Simulating startup: DB shards, API auth, ML warmup, websockets & GPU prep.</div>
            <div className="spinner-and-status">
              <div className="tiny-spinner" aria-hidden style={{ transform: `scale(${1 + displayProgress/260})` }} />
              <div className="status-text">{displayProgress < 100 ? "Loading…" : "Ready"}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default LoaderOverlay;
