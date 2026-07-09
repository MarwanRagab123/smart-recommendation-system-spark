/* ── Genre colour map ────────────────────────────────────── */
const GENRE_COLORS = {
  "Action":      { bg: "rgba(239,68,68,0.18)",    color: "#f87171", border: "rgba(239,68,68,0.3)"    },
  "Adventure":   { bg: "rgba(52,211,153,0.18)",   color: "#34d399", border: "rgba(52,211,153,0.3)"   },
  "Animation":   { bg: "rgba(56,189,248,0.18)",   color: "#38bdf8", border: "rgba(56,189,248,0.3)"   },
  "Children":    { bg: "rgba(251,191,36,0.18)",   color: "#fbbf24", border: "rgba(251,191,36,0.3)"   },
  "Comedy":      { bg: "rgba(250,204,21,0.18)",   color: "#facc15", border: "rgba(250,204,21,0.3)"   },
  "Crime":       { bg: "rgba(168,85,247,0.18)",   color: "#c084fc", border: "rgba(168,85,247,0.3)"   },
  "Documentary": { bg: "rgba(20,184,166,0.18)",   color: "#2dd4bf", border: "rgba(20,184,166,0.3)"   },
  "Drama":       { bg: "rgba(124,110,240,0.18)",  color: "#a78bfa", border: "rgba(124,110,240,0.3)"  },
  "Fantasy":     { bg: "rgba(196,125,221,0.18)",  color: "#e879f9", border: "rgba(196,125,221,0.3)"  },
  "Film-Noir":   { bg: "rgba(100,116,139,0.18)",  color: "#94a3b8", border: "rgba(100,116,139,0.3)"  },
  "Horror":      { bg: "rgba(220,38,38,0.18)",    color: "#f87171", border: "rgba(220,38,38,0.3)"    },
  "IMAX":        { bg: "rgba(34,211,238,0.18)",   color: "#22d3ee", border: "rgba(34,211,238,0.3)"   },
  "Musical":     { bg: "rgba(244,114,182,0.18)",  color: "#f472b6", border: "rgba(244,114,182,0.3)"  },
  "Mystery":     { bg: "rgba(99,102,241,0.18)",   color: "#818cf8", border: "rgba(99,102,241,0.3)"   },
  "Romance":     { bg: "rgba(236,72,153,0.18)",   color: "#ec4899", border: "rgba(236,72,153,0.3)"   },
  "Sci-Fi":      { bg: "rgba(34,211,238,0.18)",   color: "#22d3ee", border: "rgba(34,211,238,0.3)"   },
  "Thriller":    { bg: "rgba(251,146,60,0.18)",   color: "#fb923c", border: "rgba(251,146,60,0.3)"   },
  "War":         { bg: "rgba(161,98,7,0.2)",      color: "#d97706", border: "rgba(161,98,7,0.3)"     },
  "Western":     { bg: "rgba(120,53,15,0.2)",     color: "#d97706", border: "rgba(120,53,15,0.35)"   },
};

function applyGenreColors() {
  document.querySelectorAll(".genre-tag, .genre-tag-sm").forEach(el => {
    const genre = el.dataset.genre;
    const c = GENRE_COLORS[genre];
    if (c) {
      el.style.background   = c.bg;
      el.style.color        = c.color;
      el.style.borderColor  = c.border;
    }
  });
}

/* ── Loading state on form submit ─────────────────────────── */
function setupForm() {
  const form = document.getElementById("rec-form");
  const btn  = document.getElementById("submit-btn");
  if (!form || !btn) return;
  form.addEventListener("submit", () => {
    btn.classList.add("loading");
    btn.disabled = true;
  });
}

/* ── Scroll-to recommendations after load ─────────────────── */
function scrollToResults() {
  const recs = document.getElementById("recommendations");
  if (recs) {
    setTimeout(() => recs.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
  }
}

/* ── Animate rating bars on load ──────────────────────────── */
function animateBars() {
  document.querySelectorAll(".rating-fill").forEach(bar => {
    const w = bar.style.width;
    bar.style.width = "0%";
    requestAnimationFrame(() => {
      setTimeout(() => { bar.style.width = w; }, 100);
    });
  });
}

/* ── Init ─────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  applyGenreColors();
  setupForm();
  scrollToResults();
  animateBars();
});
