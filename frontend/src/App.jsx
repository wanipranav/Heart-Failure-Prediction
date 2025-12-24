import React, { useMemo, useState, useEffect } from "react";

const API_BASE = "http://127.0.0.1:8000";

const INITIAL_FORM = {
  age: 45,
  sex: 1, // 1=Male, 0=Female
  cp: 1,
  trestbps: 130,
  chol: 250,
  fbs: 0,
  restecg: 1,
  thalach: 150,
  exang: 0,
  oldpeak: 1.2,
  slope: 2,
  ca: 0,
  thal: 2,
};

const HELP_TEXT = {
  age: "Age in years. Risk generally increases with age.",
  sex: "Biological sex used by the model (Male/Female).",
  cp: "Chest pain type (0–3). Higher can indicate more severe patterns.",
  trestbps: "Resting blood pressure (mm Hg). Higher can increase risk.",
  chol: "Serum cholesterol (mg/dL). High cholesterol can increase risk.",
  fbs: "Fasting blood sugar > 120 mg/dL (1=yes, 0=no).",
  restecg: "Resting ECG results (0–2). Indicates electrical activity patterns.",
  thalach: "Maximum heart rate achieved. Lower can indicate higher risk.",
  exang: "Exercise-induced angina (1=yes, 0=no).",
  oldpeak: "ST depression induced by exercise. Higher can indicate risk.",
  slope: "Slope of peak exercise ST segment (0–2).",
  ca: "Number of major vessels colored by fluoroscopy (0–3).",
  thal: "Thalassemia / perfusion status (0–3 depending on encoding).",
};

export default function App() {
  const [modelName, setModelName] = useState("knn_pca");
  const [formData, setFormData] = useState(INITIAL_FORM);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [cols, setCols] = useState(3);
  useEffect(() => {
  const updateCols = () => {
    const w = window.innerWidth;
    if (w < 640) setCols(1);
    else if (w < 900) setCols(2);
    else setCols(3);
  };

  updateCols();
  window.addEventListener("resize", updateCols);
  return () => window.removeEventListener("resize", updateCols);
}, []);

  const fields = useMemo(
    () => [
      { key: "age", label: "Age" },
      { key: "sex", label: "Sex" },
      { key: "cp", label: "Chest Pain (cp)" },
      { key: "trestbps", label: "Resting BP (trestbps)" },
      { key: "chol", label: "Cholesterol (chol)" },
      { key: "fbs", label: "Fasting Blood Sugar (fbs)" },
      { key: "restecg", label: "Rest ECG (restecg)" },
      { key: "thalach", label: "Max Heart Rate (thalach)" },
      { key: "exang", label: "Exercise Angina (exang)" },
      { key: "oldpeak", label: "Oldpeak" },
      { key: "slope", label: "Slope" },
      { key: "ca", label: "CA" },
      { key: "thal", label: "Thal" },
    ],
    []
  );

  const modelOptions = [
    { value: "knn_pca", label: "KNN + PCA (Calibrated)" },
    { value: "logreg_pca", label: "LogReg + PCA (Calibrated)" },
  ];

  function handleChange(e) {
    const { name, value } = e.target;

    // sex is dropdown -> keep it numeric 0/1
    if (name === "sex") {
      setFormData((prev) => ({ ...prev, sex: Number(value) }));
      return;
    }

    // numeric inputs
    const num = value === "" ? "" : Number(value);
    setFormData((prev) => ({ ...prev, [name]: num }));
  }

  function resetForm() {
    setFormData(INITIAL_FORM);
    setResult(null);
    setError("");
  }

  async function onPredict(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const payload = {
        ...formData,
        // ensure numbers
        age: Number(formData.age),
        sex: Number(formData.sex),
        cp: Number(formData.cp),
        trestbps: Number(formData.trestbps),
        chol: Number(formData.chol),
        fbs: Number(formData.fbs),
        restecg: Number(formData.restecg),
        thalach: Number(formData.thalach),
        exang: Number(formData.exang),
        oldpeak: Number(formData.oldpeak),
        slope: Number(formData.slope),
        ca: Number(formData.ca),
        thal: Number(formData.thal),
      };

      const res = await fetch(`http://127.0.0.1:8000/predict?model_name=${modelName}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data?.detail || data?.error || "Request failed");

      setResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  const probPct =
    result?.probability == null ? null : Math.max(0, Math.min(1, result.probability)) * 100;

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <h1 style={styles.title}>Heart Failure Risk Prediction</h1>

        <form onSubmit={onPredict}>
          {/* Top row: model + reset */}
          <div style={styles.topRow}>
            <div style={styles.modelWrap}>
              <label style={styles.smallLabel}>Model</label>
              <select
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                style={styles.select}
              >
                {modelOptions.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <button type="button" onClick={resetForm} style={styles.resetBtn}>
              Reset
            </button>
          </div>

          {/* Inputs grid */}
          <div
            style={{
              ...styles.grid,
            gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
        }}
        >
            {fields.map(({ key, label }) => (
              <div key={key} style={styles.field}>
                <label style={styles.label}>{label}</label>

                {key === "sex" ? (
                  <>
                    <select
                      name="sex"
                      value={formData.sex}
                      onChange={handleChange}
                      style={styles.input}
                    >
                      <option value={1}>Male</option>
                      <option value={0}>Female</option>
                    </select>
                    {HELP_TEXT[key] && <div style={styles.help}>{HELP_TEXT[key]}</div>}
                  </>
                ) : (
                  <>
                    <input
                      name={key}
                      value={formData[key]}
                      onChange={handleChange}
                      type="number"
                      step={key === "oldpeak" ? "0.1" : "1"}
                      style={styles.input}
                    />
                    {HELP_TEXT[key] && <div style={styles.help}>{HELP_TEXT[key]}</div>}
                  </>
                )}
              </div>
            ))}
          </div>

          {/* Predict button */}
          <button type="submit" disabled={loading} style={styles.predictBtn}>
            {loading ? "Predicting..." : "Predict"}
          </button>

          <div style={styles.note}>
            Tip: Switch models (KNN vs LogReg) and compare probability behavior.
          </div>
        </form>

        {/* Result */}
        {error && <div style={styles.errorBox}>{error}</div>}

        {result && (
          <div style={styles.resultBox}>
            <div style={styles.resultTitle}>Result</div>

            <div style={styles.resultRow}>
              <span style={styles.resultLabel}>Model:</span>
              <span style={styles.resultValue}>{result.model_used}</span>
            </div>

            <div style={styles.resultRow}>
              <span style={styles.resultLabel}>Prediction:</span>
              <span style={styles.resultValue}>
                {result.prediction} ({result.interpretation})
              </span>
            </div>

            <div style={styles.resultRow}>
              <span style={styles.resultLabel}>Probability:</span>
              <span style={styles.resultValue}>
                {result.probability == null ? "N/A" : `${probPct.toFixed(2)}%`}
              </span>
            </div>

            {/* Simple bar */}
            {result.probability != null && (
              <div style={styles.barWrap}>
                <div style={styles.barBg}>
                  <div style={{ ...styles.barFill, width: `${probPct}%` }} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    background: "linear-gradient(180deg, #f6f7fb 0%, #ffffff 70%)",
    padding: "28px 16px",
    fontFamily:
      'ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji","Segoe UI Emoji"',
    color: "#0f172a",
  },

  card: {
    maxWidth: 980,
    margin: "0 auto",
    background: "#ffffff",
    border: "1px solid #e5e7eb",
    borderRadius: 18,
    padding: 22,
    boxShadow: "0 12px 30px rgba(15, 23, 42, 0.06)",
  },

  title: {
    textAlign: "center",
    fontSize: 30,
    fontWeight: 800,
    margin: "6px 0 18px",
    letterSpacing: "-0.4px",
  },

  topRow: {
    display: "flex",
    gap: 12,
    alignItems: "center",
    justifyContent: "space-between",
    flexWrap: "wrap",
    marginBottom: 16,
  },

  modelWrap: {
    display: "flex",
    alignItems: "center",
    gap: 10,
    minWidth: 280,
  },

  modelLabel: {
    fontSize: 13,
    color: "#475569",
    fontWeight: 700,
    minWidth: 44,
  },

  select: {
    width: 280,
    padding: "10px 12px",
    borderRadius: 12,
    border: "1px solid #e5e7eb",
    outline: "none",
    fontSize: 14,
    background: "#fff",
  },

  resetBtn: {
    padding: "10px 14px",
    borderRadius: 12,
    border: "1px solid #e5e7eb",
    background: "#fff",
    fontWeight: 700,
    cursor: "pointer",
  },

  grid: {
    display: "grid",
    gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
    gap: 16,
  },

  field: { display: "flex", flexDirection: "column", gap: 6 },

  label: { fontWeight: 800, fontSize: 13, color: "#0f172a" },

  input: {
    padding: "11px 12px",
    borderRadius: 12,
    border: "1px solid #e5e7eb",
    outline: "none",
    fontSize: 14,
    background: "#fff",
  },

  help: {
    fontSize: 11,
    color: "#b45309",
    fontWeight: 600,
    lineHeight: 1.25,
  },

  predictBtn: {
    marginTop: 18,
    width: "100%",
    padding: "14px 16px",
    borderRadius: 14,
    border: "none",
    background: "#0f172a",
    color: "white",
    fontSize: 16,
    fontWeight: 800,
    cursor: "pointer",
  },

  note: {
    marginTop: 10,
    fontSize: 12,
    color: "#64748b",
  },

  resultBox: {
    marginTop: 14,
    borderRadius: 14,
    padding: 14,
    border: "1px solid #e5e7eb",
    background: "#f8fafc",
  },

  errorBox: {
    marginTop: 14,
    borderRadius: 14,
    padding: 14,
    border: "1px solid #fecaca",
    background: "#fff1f2",
    color: "#9f1239",
    fontWeight: 700,
  },
};


// Responsive grid without Tailwind: 3 -> 2 -> 1 columns
if (typeof window !== "undefined") {
  const mq1 = window.matchMedia("(max-width: 900px)");
  const mq2 = window.matchMedia("(max-width: 560px)");
  const apply = () => {
    const grid = styles.grid;
    if (mq2.matches) grid.gridTemplateColumns = "repeat(1, minmax(0, 1fr))";
    else if (mq1.matches) grid.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
    else grid.gridTemplateColumns = "repeat(3, minmax(0, 1fr))";
  };
  apply();
  mq1.addEventListener?.("change", apply);
  mq2.addEventListener?.("change", apply);
}
