import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist/index.css";
import "@fontsource-variable/manrope/index.css";
import "./style.css";
import savedModelUrl from "./cleveland-model.json?url";
import { evaluate, explain } from "./model";

const sliders = {
  age: ["Age", "years"],
  thalach: ["Peak heart rate", "bpm"],
  trestbps: ["Resting blood pressure", "mmHg"],
  chol: ["Cholesterol", "mg/dL"],
  oldpeak: ["ST depression", ""],
  ca: ["Major vessels", ""],
};
const choices = {
  sex: ["Sex", ["Female", "Male"]],
  cp: [
    "Chest pain type",
    ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
    [1, 2, 3, 4],
  ],
  fbs: ["Fasting blood glucose > 120 mg/dL", ["No", "Yes"]],
  restecg: [
    "Resting ECG",
    ["Normal", "ST–T changes", "Left ventricular hypertrophy"],
  ],
  exang: ["Exercise-induced angina", ["No", "Yes"]],
  slope: [
    "Peak exercise ST slope",
    ["Upsloping", "Flat", "Downsloping"],
    [1, 2, 3],
  ],
  thal: [
    "Thallium test",
    ["Normal", "Fixed defect", "Reversible defect"],
    [3, 6, 7],
  ],
};
const fmt = (n) => n.toLocaleString("en-US");
const correct = (m) => m.matrix.reduce((s, r, i) => s + r[i], 0);
function Matrix({ record, model }) {
  const { matrix } = model;
  const [hover, set] = useState(null);
  const cell = hover ?? (record && [record.actual, record.pred]);
  return (
    <section>
      <div className="row">
        <h2>Confusion matrix</h2>
        <small>61 test records</small>
      </div>
      <p>Rows show actual classes. Columns show predictions.</p>
      <div className="matrix" onMouseLeave={() => set(null)}>
        <i />
        {matrix.map((_, i) => (
          <small key={i}>{i}</small>
        ))}
        {matrix.map((r, i) => (
          <React.Fragment key={i}>
            <small>{i}</small>
            {r.map((n, j) => (
              <span
                key={j}
                className={cell?.[0] === i && cell[1] === j ? "active" : ""}
                onMouseEnter={() => set([i, j])}
                style={{
                  backgroundColor:
                    "rgba(29,95,191," +
                    (0.04 + 0.96 * Math.sqrt(n / Math.max(...matrix.flat()))) +
                    ")",
                  color: n > 10 ? "white" : "#183d6a",
                }}
              >
                {n}
              </span>
            ))}
          </React.Fragment>
        ))}
      </div>
      <p className="legend">
        {cell
          ? "Actual " +
            cell[0] +
            " → predicted " +
            cell[1] +
            " · count " +
            matrix[cell[0]][cell[1]]
          : "The diagonal shows correct predictions."}
      </p>
      <div className="stats">
        {[
          ["Correct", correct(model) + " / 61"],
          ["Accuracy", fixed((correct(model) / 61) * 100, 1) + "%"],
          ["Macro F1", fixed(model.f1, 3)],
        ].map(([label, value]) => (
          <div key={label}>
            <small>{label}</small>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}
const fixed = (n, d = 2) => n.toFixed(d);
const signed = (n, d = 2) => (n > 0 ? "+" : "") + fixed(n, d);
const labels = {
  ...sliders,
  ...choices,
  bias: ["Intercept"],
  missing: ["Missing ca or thal"],
};
function describe(key, v) {
  if (v == null) return "missing";
  if (!choices[key]) return fmt(v);
  const [, names, codes] = choices[key];
  return names[codes ? codes.indexOf(v) : v];
}
function Reasons({ base, x, now, before }) {
  const { a, b, rows, initial, final } = explain(now, before);
  const edited = Object.keys(x).filter((k) => x[k] !== base.x[k]);
  const changed = edited.length > 0;
  const sorted = [...rows].sort(
    (r, s) => Math.abs(s.value) - Math.abs(r.value),
  );
  const changes = rows
    .filter((r) => edited.includes(r.key) || r.delta !== 0)
    .sort((r, s) => Math.abs(s.delta) - Math.abs(r.delta));
  return (
    <section>
      <h2>{changed ? "What changed" : "Why the model chose class " + a}</h2>
      <p>
        Class {a} is compared with{" "}
        {a !== before.pred ? "the original prediction" : "the runner-up"}, class{" "}
        {b}. Positive values favor class {a}. Negative values favor class {b}.
      </p>
      <div className="note">
        {changed ? (
          <>
            The prediction for record #{base.id}{" "}
            {a === before.pred
              ? "stayed at class " + a
              : "changed from class " + before.pred + " to class " + a}
            . The score difference between classes {a} and {b} went from{" "}
            {signed(initial, 3)} to {signed(final, 3)}.
          </>
        ) : (
          <>
            The four largest contributions are shown below. The score difference
            is {signed(final, 3)}. Adjust an input to see how it affects the
            prediction.
          </>
        )}
      </div>
      {(changed ? changes : sorted.slice(0, 4)).map((r) => (
        <div className="reason row" key={r.key}>
          <div>
            {labels[r.key][0]}
            {changed && r.key !== "missing" && (
              <small>
                {describe(r.key, base.x[r.key])} → {describe(r.key, x[r.key])}
              </small>
            )}
          </div>
          <b>{signed(changed ? r.delta : r.value, 3)}</b>
        </div>
      ))}
      <details>
        <summary>All score contributions</summary>
        <p>
          Each class score includes the feature weight multiplied by its
          processed value. This table shows the difference between those
          contributions for classes {a} and {b} before softmax. Categories are
          grouped by input. These values explain the model’s scores. They do not
          establish medical causes.
        </p>
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Contribution</th>
              <th>Change</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => (
              <tr key={r.key}>
                <td>{labels[r.key][0]}</td>
                <td>{signed(r.value, 3)}</td>
                <td>{signed(r.delta, 3)}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td>Total</td>
              <td>{signed(final, 3)}</td>
              <td>{signed(final - initial, 3)}</td>
            </tr>
          </tfoot>
        </table>
        <p>
          Changes are relative to record #{base.id}. The model applies ln(1 + x)
          to cholesterol and ST depression and standardizes six numeric
          features. Values are rounded for display.
        </p>
      </details>
    </section>
  );
}
function App({ data: { cases, models, bounds } }) {
  const dialog = React.useRef(null);
  const [result, setResult] = useState(null);
  function predict() {
    setResult(evaluate(models[idx], x));
    dialog.current.showModal();
  }

  const [base, choose] = useState(cases.find((c) => c.id === 57)),
    [x, change] = useState(base.x),
    [idx, setIdx] = useState(0);
  const model = models[idx];
  const now = evaluate(model, x),
    before = evaluate(model, base.x);
  const match = cases.find((c) =>
    Object.keys(bounds).every((k) => c.x[k] === x[k]),
  );
  const update = (k) => (e) =>
    change({
      ...x,
      [k]: e.target.value === "" ? null : Number(e.target.value),
    });
  return (
    <>
      <header>
        <div className="row wrap">
          <b>
            <svg
              width="35"
              height="28"
              viewBox="0 0 35 28"
              fill="none"
              stroke="currentColor"
              strokeWidth="3"
              strokeLinejoin="round"
            >
              <path d="M0 15H8L13 3L20 25L25 10L28 15H35" />
            </svg>
            RetakeRunners
          </b>
          <small>Team 62　 /　 Week 4</small>
        </div>
      </header>
      <main className="wrap">
        <div className="row title">
          <div>
            <h1>Heart disease classification</h1>
            <p>
              Logistic regression uses 13 patient measurements to predict one of
              five classes in the Cleveland dataset. Class 0 means no diagnosed
              heart disease in the record, while classes 1–4 represent disease
              categories.
            </p>
          </div>
          <div className="switch">
            {models.map((m, i) => (
              <button
                key={i}
                aria-pressed={i === idx}
                onClick={() => setIdx(i)}
              >
                {i ? "Tuned" : "Original"} · C = {fmt(m.C)}
              </button>
            ))}
          </div>
        </div>
        <article>
          <section className="inputs">
            <a className="mobileResult" href="#prediction">
              Class {before.pred} → {now.pred} ·{" "}
              {fixed(now.prob[now.pred] * 100, 1)}%　View explanation
            </a>
            <div className="row">
              <h2>Patient measurements</h2>
              <button onClick={() => change(base.x)}>↺　Reset</button>
            </div>
            <div className="sample row">
              <label htmlFor="case">Test example</label>
              <select
                id="case"
                value={base.id}
                onChange={(e) => {
                  const c = cases.find((c) => c.id === +e.target.value);
                  choose(c);
                  change(c.x);
                }}
              >
                {[...cases]
                  .sort((a, b) => a.id - b.id)
                  .map((c) => (
                    <option value={c.id} key={c.id}>
                      Record #{c.id}
                    </option>
                  ))}
              </select>
            </div>
            <div className="grid">
              {Object.entries(sliders).map(([k, [title, unit]]) => {
                const [min, max] = bounds[k];
                return (
                  <label key={k}>
                    <div className="row">
                      {title}
                      {k === "ca" && (
                        <span>
                          <input
                            type="checkbox"
                            aria-label="Missing vessel count"
                            checked={x.ca === null}
                            onChange={(e) =>
                              change({
                                ...x,
                                ca: e.target.checked
                                  ? null
                                  : (base.x.ca ?? model.fill[0]),
                              })
                            }
                          />{" "}
                          Missing
                        </span>
                      )}
                      <output>
                        {x[k] === null ? "Missing" : fmt(x[k])}{" "}
                        <small>{unit}</small>
                      </output>
                    </div>
                    <input
                      type="range"
                      aria-label={title}
                      min={min}
                      max={max}
                      value={x[k] ?? model.fill[0]}
                      disabled={x[k] === null}
                      step={k === "oldpeak" ? 0.1 : 1}
                      onChange={update(k)}
                    />
                    <small className="row">
                      {fmt(min)}
                      <span>{fmt(max)}</span>
                    </small>
                  </label>
                );
              })}
            </div>
            <div className="grid fields">
              {Object.entries(choices).map(([k, [title, labels, values]]) => (
                <label key={k}>
                  {title}
                  <select value={x[k] ?? ""} onChange={update(k)}>
                    {k === "thal" && <option value="">Missing</option>}
                    {labels.map((v, i) => (
                      <option key={i} value={values?.[i] ?? i}>
                        {values ? values[i] + " · " : ""}
                        {v}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
            {(x.ca === null || x.thal === null) && (
              <p>
                The model fills missing values using the most frequent training
                values (
                {[
                  x.ca === null && "ca = " + model.fill[0],
                  x.thal === null && "thal = " + model.fill[1],
                ]
                  .filter(Boolean)
                  .join(", ")}
                ). The missing-value indicator is active.
              </p>
            )}
            <button className="black predict compact" onClick={predict}>
              Predict
            </button>
          </section>
          <aside>
            <section aria-live="polite" id="prediction">
              <div className="row">
                <h2>Live preview</h2>
                <small>{match ? "Record #" + match.id : "Custom inputs"}</small>
              </div>
              <div className="results">
                <div>
                  <small>Prediction</small>
                  <strong>Class {now.pred}</strong>
                </div>
                <div>
                  <small>{match ? "Actual class" : "Before edits"}</small>
                  <strong>Class {match?.actual ?? before.pred}</strong>
                </div>
              </div>
              <p>
                {match
                  ? match.actual === now.pred
                    ? "The prediction matches the record."
                    : "The prediction differs from the record."
                  : "The actual class is unknown."}{" "}
                {now.pred === 0
                  ? "Class 0 means no recorded diagnosis."
                  : "Classes 1–4 represent disease categories."}
              </p>
              <div className="bars">
                {now.prob.map((v, i) => (
                  <div
                    className={"bar " + (i === now.pred ? "winner" : "")}
                    key={i}
                  >
                    <span>Class {i}</span>
                    <div>
                      <i style={{ width: v * 100 + "%" }} />
                    </div>
                    <span>{fixed(v * 100, 1)}%</span>
                    <small>{signed((v - before.prob[i]) * 100, 1)}</small>
                  </div>
                ))}
              </div>
              <small>
                Model probabilities · change from record #{base.id} in
                percentage points
              </small>
              <button className="black predict" onClick={predict}>
                Predict
              </button>
            </section>
            <Reasons {...{ base, x, now, before }} />
          </aside>
        </article>
        <div className="quality">
          <Matrix
            model={model}
            record={match && { ...match, pred: now.pred }}
          />
          <section>
            <h2>Test set comparison</h2>
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Accuracy</th>
                  <th>Macro F1</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m, i) => (
                  <tr key={i} className={i === idx ? "selected" : ""}>
                    <td>
                      {i ? "Tuned" : "Original"} · C = {fmt(m.C)}
                    </td>
                    <td>{fixed((correct(m) / 61) * 100, 1)}%</td>
                    <td>{fixed(m.f1, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p>
              With C = 0.3, the model classified one more record correctly out
              of 61. It identified more class 0 cases but fewer class 1 cases.
              Both versions missed all three class 4 cases.
            </p>
            <p>
              The original model is the default because it scored higher on the
              report’s main metric, macro F1, which gives each class equal
              weight.
            </p>
            <details>
              <summary>How we evaluated the models</summary>
              <p>
                We split 303 Cleveland records into 242 training and 61 test
                records, preserving class proportions with random_state = 42.
                Lower C increases regularization. We compared seven C values
                using mean macro F1 across five training folds. The score was{" "}
                {fixed(models[0].cv[0], 3)} for C = 1 and{" "}
                {fixed(models[1].cv[0], 3)} for C = 0.3. The gain did not carry
                over to the test set.
              </p>
            </details>
          </section>
        </div>
        <dialog ref={dialog} aria-labelledby="answer">
          {result && (
            <>
              <p>Logistic Regression · C = {fmt(model.C)}</p>
              <h2 id="answer">Prediction · Class {result.pred}</h2>
              <p>
                {result.pred === 0
                  ? "Class 0 means no diagnosed heart disease in the Cleveland record."
                  : "This is one of four heart disease categories in the Cleveland dataset."}
              </p>
              <p>
                The model assigns this class a probability of{" "}
                {fixed(result.prob[result.pred] * 100, 1)}%. The next most
                likely is class {result.rank[1]} (
                {fixed(result.prob[result.rank[1]] * 100, 1)}%).
              </p>
              <div className="note">
                For educational use only. Do not use this prediction for
                diagnosis.
              </div>
              <button
                className="black predict"
                onClick={() => dialog.current.close()}
              >
                Close
              </button>
            </>
          )}
        </dialog>
        <footer className="row">
          <span>Educational project. Not for medical diagnosis.</span>
          <a href="https://archive.ics.uci.edu/dataset/45/heart+disease">
            UCI Heart Disease ↗
          </a>
        </footer>
      </main>
    </>
  );
}
const root = createRoot(document.getElementById("root"));
async function load() {
  root.render(<main className="wrap">Loading model…</main>);
  try {
    const response = await fetch(savedModelUrl);
    if (!response.ok) throw Error();
    const data = await response.json();
    root.render(<App data={data} />);
  } catch {
    root.render(
      <main className="wrap">
        Could not load the model. <button onClick={load}>Retry</button>
      </main>,
    );
  }
}
load();
