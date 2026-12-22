// Renders the benchmark's clean pages and their ground truth. Step one of two; degrade.py is step two.
//
//   npm i katex && node render_pages.js <out_dir>          (playwright with a Chromium must be resolvable)
//
// Every page is an A4 sheet rendered at 300 dpi, which degrade.py turns into a 100 dpi "scan". The
// content is original and seeded, so the set is reproducible for a given font set. The truth holds
// the text of each paragraph, each table's cells and each formula's LaTeX.
const fs = require('fs'), path = require('path');
const { chromium } = require('playwright');
const katexDir = path.dirname(require.resolve('katex/package.json'));
const katex = require('katex');
const out = process.argv[2];
fs.mkdirSync(out, { recursive: true });

let seed = 1;
const rnd = () => ((seed = (seed * 48271) % 2147483647) / 2147483647);
const int = (a, b) => a + Math.floor(rnd() * (b - a + 1));
const money = (a, b) => int(a, b).toLocaleString('en-US') + '.' + String(int(0, 99)).padStart(2, '0');

const P = [
  'The survey was carried out between March and October, when the river stands low enough for the lower terraces to be reached on foot. Each of the nine stations was visited at least twice, and the readings were taken by two observers working independently of one another.',
  'Most of the older buildings along the quay were raised on timber piles, and it is the condition of these piles, rather than that of the walls above them, which decides how long a warehouse may safely remain in use. Where the timber has stayed wet it is as sound as on the day it was driven.',
  'A committee of five members was appointed to examine the accounts. It met on eleven occasions and heard evidence from the treasurer, the harbour master and the two engineers responsible for the northern extension, whose report is printed as an appendix.',
  'It is worth asking why the smaller workshops survived while the larger ones closed. Rents were no lower, and wages were if anything a little higher; but the small shops could change what they made within a week, and they carried almost no stock from one season to the next.',
  'The method has one practical weakness. If the sample is allowed to dry before weighing, the surface layer hardens and traps the moisture beneath it, so that the final figure is too high by an amount which depends on the thickness of the sample and cannot be corrected afterwards.',
  'Visitors who arrive by the coast road see the lighthouse first, then the long grey roof of the market, and only at the last turning the town itself, folded into the hillside as though it had been put away for the winter.',
  'No single cause explains the decline. The new bridge took the ferry traffic, the railway took the grain, and by the time the canal had been widened there was very little left for it to carry except coal and, in the summer months, a few pleasure boats.',
  'Temperatures were recorded every fifteen minutes with a calibrated probe placed at a depth of forty centimetres. Readings taken within one hour of rainfall were excluded, which removed 214 of the 6,840 observations and left the seasonal averages almost unchanged.',
  'The proposal was adopted by 27 votes to 9, with 4 abstentions. Members asked that a further report be prepared before the end of the financial year, setting out the cost of the scheme and the arrangements for its supervision.',
  'We thank the staff of the regional archive for their patience, and in particular for allowing us to photograph the ledgers of 1874 to 1891, which had not been opened since they were deposited.',
  'In practice the operator needs only three controls. The first sets the speed of the belt, the second the pressure of the rollers, and the third stops the machine at once; everything else can be left as the manufacturer adjusted it.',
  'Paper made from cotton rag keeps its strength for centuries, whereas paper made from untreated wood pulp turns brown and brittle within a lifetime. The difference lies in the acid left behind by the process, and not in the fibre itself.',
];
const S = [
  'Each value is the mean of three repeated measurements.',
  'The remaining cases follow by the same argument.',
  'We assume throughout that the function is continuous on the closed interval.',
  'Substituting this result into the previous equation gives the final form.',
  'The constant depends only on the dimension and not on the choice of basis.',
  'This estimate is used repeatedly in the sections that follow.',
];

function page(name, css, build, degrade) {
  const t = { name, text: [], tables: [], formulas: [], degrade: degrade || {} };
  const h = {
    h1: s => (t.text.push(s), `<h1>${s}</h1>`),
    h2: s => (t.text.push(s), `<h2>${s}</h2>`),
    p: s => (t.text.push(s), `<p>${s}</p>`),
    li: a => `<ol>${a.map(s => (t.text.push(s), `<li>${s}</li>`)).join('')}</ol>`,
    raw: s => s,
    // Inline math: excluded from the text truth's paragraphs, scored as a formula.
    pm: s => {
      const parts = s.split('$');
      let html = '';
      parts.forEach((x, i) => {
        if (i % 2) { t.formulas.push(x); html += katex.renderToString(x, { output: 'html' }); }
        else { if (x.trim().length > 12) t.text.push(x.trim()); html += x; }
      });
      return `<p>${html}</p>`;
    },
    eq: (s, n) => (t.formulas.push(s),
      `<div class=eq><span></span>${katex.renderToString(s, { displayMode: true, output: 'html' })}<span>${n ? '(' + n + ')' : ''}</span></div>`),
    table: (rows, cls) => (t.tables.push(rows),
      `<table class="${cls || 'ruled'}">${rows.map((r, i) => `<tr>${r.map(c => i ? `<td>${c}</td>` : `<th>${c}</th>`).join('')}</tr>`).join('')}</table>`),
    cap: s => (t.text.push(s), `<div class=cap>${s}</div>`),
  };
  return { name, css, body: build(h), truth: t };
}

const pages = [
  page('01_letter', 'body{font:11.5pt "Liberation Serif"}p{margin:0 0 5mm}', h =>
    h.p('Harbour Trust Office, 14 Quay Street, Northport') + h.p('14 March 2019') + h.p('Dear Mrs Aldington,') +
    [P[2], P[8], P[9]].map(h.p).join('') + h.p('Yours sincerely,') + h.p('Thomas Verrill, Secretary')),
  page('02_book', 'body{font:11pt/1.45 "Liberation Serif";text-align:justify}p{margin:0;text-indent:6mm}h1{text-align:center;font-size:16pt}', h =>
    h.h1('The Harbour in Winter') + [P[1], P[5], P[6], P[3], P[11], P[0], P[10], P[4]].map(h.p).join('')),
  page('03_two_column', 'body{font:9.5pt/1.3 "Liberation Serif";text-align:justify}h1{font-size:17pt;text-align:center}h2{font-size:11pt}.c{columns:2;column-gap:8mm}p{margin:0 0 2.5mm}', h =>
    h.h1('Seasonal Change on the Lower Terraces') + '<div class=c>' + h.h2('1. Introduction') + h.p(P[0]) + h.p(P[6]) + h.h2('2. Method') + h.p(P[7]) + h.p(P[4]) + h.p(P[10]) +
    h.h2('3. Results') + h.p(P[1]) + h.p(P[3]) + h.h2('4. Discussion') + h.p(P[11]) + h.p(P[5]) + h.p(P[2]) + h.h2('Acknowledgements') + h.p(P[9]) + '</div>'),
  page('04_ruled_table', 'body{font:10.5pt "Liberation Sans"}', h =>
    h.h1('Station Readings') + h.p(P[7]) + h.cap('Table 1. Mean readings by station and month.') +
    h.table([['Station', 'Depth (m)', 'March', 'May', 'July', 'September', 'Mean'], ...'Alder Birch Cedar Elm Hazel Larch Maple Oak Rowan Willow'.split(' ').map(n =>
      [n, (int(10, 99) / 10).toFixed(1), ...[0, 0, 0, 0, 0].map(() => (int(400, 2400) / 100).toFixed(2))])]) + h.p(S[0])),
  page('05_financial', 'body{font:9.5pt "Liberation Sans"}', h =>
    h.h1('Consolidated Balance Sheet') + h.cap('All amounts in thousands of euros') +
    h.table([['Assets', '2023', '2022', '2021'], ...['Cash and equivalents', 'Trade receivables', 'Inventories', 'Prepaid expenses', 'Property and equipment', 'Intangible assets', 'Deferred tax', 'Total assets'].map(n => [n, money(900, 98000), money(900, 98000), money(900, 98000)])], 'open') +
    h.table([['Liabilities', '2023', '2022', '2021'], ...['Trade payables', 'Short-term borrowings', 'Accrued expenses', 'Long-term debt', 'Pension obligations', 'Share capital', 'Retained earnings', 'Total liabilities'].map(n => [n, money(900, 98000), money(900, 98000), money(900, 98000)])], 'open') +
    h.p('The accompanying notes form an integral part of these financial statements.')),
  page('06_math_text', 'body{font:11pt/1.4 "Liberation Serif"}p{margin:0 0 3mm}', h =>
    h.h1('Bounds for Smooth Functions') + h.pm('Let $f$ be a function with derivative $f\'(x)$ bounded by $M$ on the closed interval $[a,b]$, and write $h = (b-a)/n$ for the width of each part.') +
    h.eq('\\int_a^b f(x)\\,dx = \\sum_{i=0}^{n-1} f(x_i)\\,h + R_n', 1) + h.p(S[2]) + h.pm('The remainder satisfies $|R_n| \\le \\frac{M(b-a)^2}{2n}$ and therefore tends to zero as the number of parts increases.') +
    h.eq('f(x) = \\sum_{k=0}^{\\infty} \\frac{f^{(k)}(a)}{k!}(x-a)^k', 2) + h.p(S[3]) + h.eq('\\lim_{n\\to\\infty}\\left(1+\\frac{x}{n}\\right)^n = e^x', 3) + h.p(S[5]) + h.p(P[4])),
  page('07_derivation', 'body{font:11pt "Liberation Serif"}', h =>
    h.h1('Worked Solutions') + h.p('Problem 1. Find the roots of the general quadratic.') + h.eq('ax^2+bx+c=0') + h.eq('x=\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}') +
    h.p('Problem 2. Evaluate the Gaussian integral.') + h.eq('\\int_{-\\infty}^{\\infty} e^{-x^2}\\,dx=\\sqrt{\\pi}') + h.p('Problem 3. Write the rotation in matrix form.') +
    h.eq('\\begin{pmatrix} x\' \\\\ y\' \\end{pmatrix}=\\begin{pmatrix} \\cos\\theta & -\\sin\\theta \\\\ \\sin\\theta & \\cos\\theta \\end{pmatrix}\\begin{pmatrix} x \\\\ y \\end{pmatrix}') +
    h.p('Problem 4. State the wave equation and one solution.') + h.eq('\\frac{\\partial^2 u}{\\partial t^2}=c^2\\frac{\\partial^2 u}{\\partial x^2}') + h.eq('u(x,t)=A\\sin(kx-\\omega t+\\varphi)') +
    h.p('Problem 5. Sum the series.') + h.eq('\\sum_{n=1}^{\\infty}\\frac{1}{n^2}=\\frac{\\pi^2}{6}')),
  page('08_mixed_paper', 'body{font:10.5pt/1.35 "Liberation Serif"}p{margin:0 0 3mm}', h =>
    h.h1('Drying Rates of Thin Samples') + h.p(P[4]) + h.h2('Model') + h.pm('The mass lost per unit time is taken as proportional to the difference $m - m_0$ between the present and the final mass.') +
    h.eq('\\frac{dm}{dt}=-\\lambda\\,(m-m_0)', 1) + h.eq('m(t)=m_0+(m_1-m_0)\\,e^{-\\lambda t}', 2) + h.h2('Measurements') + h.cap('Table 2. Fitted parameters for four sample thicknesses.') +
    h.table([['Thickness (mm)', 'Rate', 'Final mass (g)', 'Error (%)'], ['0.5', '0.182', '12.41', '1.3'], ['1.0', '0.097', '24.86', '1.9'], ['2.0', '0.051', '49.63', '2.4'], ['4.0', '0.026', '99.20', '3.8']]) + h.p(S[0]) + h.p(P[7]) + h.p(P[11])),
  page('09_invoice', 'body{font:10pt "Liberation Sans"}.two{display:flex;justify-content:space-between}', h =>
    h.h1('INVOICE') + '<div class=two><div>' + h.p('Fenwick Instruments Ltd') + h.p('Unit 7, Mill Lane, Carrow') + '</div><div>' + h.p('Invoice No. 2024-0817') + h.p('Date: 5 June 2024') + '</div></div>' +
    h.table([['Item', 'Description', 'Qty', 'Unit price', 'Amount'], ...[['A-104', 'Pressure gauge, brass'], ['A-221', 'Flow meter, 25 mm'], ['B-016', 'Valve seal kit'], ['B-342', 'Copper pipe, 3 m'], ['C-009', 'Calibration service'], ['C-118', 'Delivery and handling']].map(r => [...r, String(int(1, 24)), money(4, 320), money(60, 4200)])]) +
    h.p('Payment is due within thirty days of the invoice date.') + h.p('Please quote the invoice number with your remittance.'), { tint: 0.86, noise: 9 }),
  page('10_list', 'body{font:11pt "Liberation Sans"}h2{font-size:12.5pt;margin:6mm 0 2mm}li{margin:1mm 0}ol{margin:0 0 0 4mm}', h =>
    h.h1('Site Inspection Checklist') + h.h2('Before arrival') + h.li(['Confirm the appointment with the site manager', 'Check that the probe has been calibrated', 'Print the plan of the lower level']) +
    h.h2('On site') + h.li(['Record the time and the weather', 'Photograph each doorway from both sides', 'Measure the depth of water in the sump', 'Note any cracks wider than 2 mm']) +
    h.h2('Electrical') + h.li(['Test the emergency lighting', 'Read the main meter']) + h.h2('After the visit') + h.li(['File the report within 5 working days', 'Return the keys to the office']) + h.h2('Contact') + h.p('Telephone 0555 014 226, weekdays from 8.30 to 17.00')),
  page('11_poor_scan', 'body{font:11pt/1.4 "Liberation Serif"}p{margin:0 0 4mm}', h =>
    h.h1('Report of the Committee') + [P[2], P[8], P[1], P[6], P[10]].map(h.p).join(''), { angle: 1.1, noise: 16, blur: 0.9, tint: 0.8, specks: 500 }),
  page('12_two_column_mixed', 'body{font:9.5pt/1.3 "Liberation Serif";text-align:justify}h1{font-size:16pt;text-align:center}h2{font-size:11pt}.c{columns:2;column-gap:8mm}p{margin:0 0 2.5mm}', h =>
    h.h1('Load Limits of Timber Piles') + '<div class=c>' + h.h2('1. Background') + h.p(P[1]) + h.p(P[0]) + h.h2('2. Theory') + h.p(S[4]) + h.eq('\\sigma=\\frac{F}{A}+\\frac{My}{I}', 1) + h.eq('F_c=\\frac{\\pi^2EI}{(KL)^2}', 2) + h.p(S[1]) +
    h.h2('3. Tests') + h.cap('Table 1. Failure load by diameter.') + h.table([['Pile', 'Diameter', 'Load (kN)'], ['P1', '180', '214.5'], ['P2', '220', '318.2'], ['P3', '260', '451.7'], ['P4', '300', '602.9']]) + h.p(P[4]) + h.h2('4. Conclusion') + h.p(P[3]) + h.p(P[11]) + '</div>', { angle: -0.5, noise: 8 }),
];

(async () => {
  const browser = await chromium.launch();
  const css = fs.readFileSync(katexDir + '/dist/katex.min.css', 'utf8').replace(/url\(fonts\//g, `url(file://${katexDir}/dist/fonts/`);
  for (const p of pages) {
    const file = path.join(out, p.name + '.html');
    fs.writeFileSync(file, `<!doctype html><meta charset=utf8><style>${css}
      html{background:#fff}body{margin:0;width:174mm;padding:18mm;color:#111}h1{font-size:18pt;margin:0 0 6mm}h2{margin:4mm 0 2mm}
      table{border-collapse:collapse;width:100%;margin:3mm 0 6mm}td,th{padding:1.4mm 2mm;text-align:left}.ruled td,.ruled th{border:.3mm solid #222}
      .open th{border-bottom:.4mm solid #222}.open td:not(:first-child),.open th:not(:first-child){text-align:right}.cap{margin:3mm 0 1mm}
      .eq{display:flex;justify-content:space-between;align-items:center;margin:4mm 0}.katex-display{margin:0}${p.css}</style>${p.body}`);
    const tab = await browser.newPage({ viewport: { width: 794, height: 1123 }, deviceScaleFactor: 300 / 96 });
    await tab.goto('file://' + file);
    await tab.evaluate(() => document.fonts.ready);
    const height = await tab.evaluate(() => document.documentElement.scrollHeight);
    if (height > 1123) throw new Error(`${p.name} overflows the page: ${height}`);
    await tab.screenshot({ path: path.join(out, p.name + '.png') });
    await tab.close();
  }
  await browser.close();
  fs.writeFileSync(path.join(out, 'truth.json'), JSON.stringify(pages.map(p => p.truth), null, 1));
})();
