// Group transformed columns by raw input, preserving Week 4 column order.
export function evaluate(m, x) {
  const groups = {};
  const add = (key, value) => {
    (groups[key] ??= []).push(value);
  };
  const nums = {
    age: x.age,
    trestbps: x.trestbps,
    thalach: x.thalach,
    ca: x.ca ?? m.fill[0],
    chol: Math.log1p(x.chol),
    oldpeak: Math.log1p(x.oldpeak),
  };
  Object.entries(nums).forEach(([key, v], i) =>
    add(key, (v - m.mean[i]) / m.scale[i]),
  );
  for (const [key, values] of Object.entries({
    cp: [2, 3, 4],
    restecg: [1, 2],
    slope: [2, 3],
    thal: [6, 7],
  })) {
    for (const v of values) add(key, Number((x[key] ?? m.fill[1]) === v));
  }
  for (const key of ["sex", "fbs", "exang"]) add(key, x[key]);
  add("missing", Number(x.ca === null || x.thal === null));
  const contributions = { bias: m.bias };
  let i = 0;
  for (const [key, values] of Object.entries(groups)) {
    contributions[key] = m.weights.map((w) =>
      values.reduce((s, v, j) => s + w[i + j] * v, 0),
    );
    i += values.length;
  }
  const scores = m.bias.map((_, i) =>
    Object.values(contributions).reduce((s, v) => s + v[i], 0),
  );
  const rank = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const exp = scores.map((v) => Math.exp(v - scores[rank[0]]));
  const total = exp.reduce((a, b) => a + b);
  return {
    pred: rank[0],
    rank,
    scores,
    contributions,
    prob: exp.map((v) => v / total),
  };
}
export function explain(now, before) {
  const a = now.pred,
    b = before.pred === a ? now.rank[1] : before.pred;
  const gap = (v) => v[a] - v[b];
  const rows = Object.entries(now.contributions).map(([key, v]) => {
    const value = gap(v);
    return { key, value, delta: value - gap(before.contributions[key]) };
  });
  return { a, b, rows, initial: gap(before.scores), final: gap(now.scores) };
}
