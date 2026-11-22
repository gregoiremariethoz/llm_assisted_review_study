// Preregistration of the analysis of the extended corpus (written before any model is run on it).
// Regenerate: NODE_PATH=<folder with the docx npm package> node paper/make_prereg.js paper/Preregistration_extended_corpus.docx
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber,
} = require("docx");

const OUT = process.argv[2];
const W = 9026;
function runs(text) {
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true }) : new TextRun(t));
}
const p = (t) => new Paragraph({ spacing: { after: 120, line: 290 }, children: runs(t) });
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 280, after: 120 }, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 280 }, children: runs(t) });
const note = (t) => new Paragraph({ spacing: { after: 120 }, children: [new TextRun({ text: t, italics: true, color: "555555" })] });
const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
function table(widths, rows) {
  return new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((cells, r) => new TableRow({ tableHeader: r === 0, children: cells.map((c, i) => new TableCell({
      borders: { top: border, bottom: border, left: border, right: border }, width: { size: widths[i], type: WidthType.DXA },
      shading: r === 0 ? { fill: "E8EEF4", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: [new TextRun({ text: c, bold: r === 0, size: 19 })] })] })) })) });
}
const gap = () => new Paragraph({ spacing: { after: 60 }, children: [] });

const children = [
  new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Preregistration", size: 22, color: "555555" })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, spacing: { after: 120 }, children: [new TextRun("Automated assessment of manuscripts versus editorial decisions: analysis plan for the extended Copernicus corpus")] }),
  note("Written on 13 October 2026, before any language model was run on the extended corpus. The corpus itself (which papers, which decisions) was being assembled at the time; no model output on it had been produced or seen. The code version is fixed by the git tag copernicus-prereg-v1."),

  h1("1. Why this plan"),
  p("A pilot study on 98 preprints (50 rejected after public review, 48 accepted) compared several ways of using a language model to assess a manuscript with the editorial decision. The pilot suggested that checking claims one by one does not separate rejected from accepted papers, while a judgement of the whole paper does, mainly through general signs of quality. Because the pilot was used to develop and correct the methods, its numbers may be optimistic or pessimistic by chance. This plan states in advance what we expect on a new, independent set of papers and how we will analyse it, so that the results cannot be shaped by what we see."),

  h1("2. Data"),
  bullet("**Source.** All discussion preprints of the Copernicus journals posted from 2016 to 2023, listed from Crossref, excluding EGUsphere (whose pages do not state the editorial decision) and the 98 pilot papers."),
  bullet("**Rejected papers.** Preprints without a final article whose web page states that the manuscript or its revision \"was not accepted\". Withdrawn, retracted and \"final paper not foreseen\" preprints are excluded."),
  bullet("**Sample.** Rejected papers are put in random order (seed 2026) and taken in that order until 500 pairs are formed."),
  bullet("**Comparison papers.** For each rejected paper, one accepted preprint from the same journal and the same posting year, with the most similar title and abstract (word frequency similarity), no shared author, no near identical title (possible resubmission), and not used for another pair. Rejected papers without a possible comparison paper, or whose PDF cannot be downloaded, are skipped."),
  bullet("**Reference.** The editorial decision (rejected or accepted). No reasons for rejection are labelled in this corpus."),

  h1("3. Methods to be run"),
  p("All model based methods use Mistral Large 3 (API name mistral-large-latest, version 2512) with the prompts in the tagged code, reading the preprint text as parsed by PaperChecker (reference list and page margins removed). No method sees the reviews, the decision or any later version of the paper."),
  table([2600, 4026, 2400], [
    ["Method", "What is done", "Papers"],
    ["B. Overall judgement", "One reading of the whole paper: recommendation, probability of acceptance, five scores", "All pairs, one run"],
    ["C. Severity of testing", "How severely the 3 to 5 main conclusions were tested", "All pairs, one run"],
    ["E. Structured assessments", "Six separate assessments (methods, derivations, validation, support of conclusions, data, presentation) and a final judgement from them", "First 250 pairs, one run"],
    ["A. Falsification of claims (PaperChecker)", "As in the pilot: 5 claims, literature search with the posting date as cutoff, resubmissions, final papers and citing works withheld", "First 50 pairs"],
    ["D. Serious flaws (Mistral Large 4)", "List of the most serious problems and probability of acceptance", "First 50 pairs, if run time allows"],
    ["Text features", "Length, figures, tables, references, sentence length, readability, title and abstract length; logistic regression, cross validated", "All pairs"],
    ["Recognition check", "From title and abstract only: does the model recognise the paper and know its fate?", "All pairs"],
  ]),
  gap(),
  p("Each run that fails (malformed answer, time out) is repeated up to two times. Papers still missing are excluded with their pair, and their number is reported."),

  h1("4. Hypotheses"),
  p("Values in brackets are the pilot results. AUROC is the probability that a randomly chosen accepted paper receives a more favourable score than a randomly chosen rejected one: 0.5 means no separation, 1 means perfect separation."),
  table([700, 5226, 3100], [
    ["", "Prediction", "Test"],
    ["H1", "Checking claims one by one (A) does not separate the groups usefully: AUROC at most 0.60 [0.54].", "Point estimate of AUROC"],
    ["H2", "The overall judgement (B) separates the groups better than chance [0.67].", "One sided bootstrap test, AUROC > 0.5"],
    ["H3", "Severity of testing (C) does not separate the groups usefully: AUROC at most 0.60 [0.52].", "Point estimate of AUROC"],
    ["H4", "Structured assessments (E) do not do better than the overall judgement [0.65 against 0.67].", "Paired bootstrap of AUROC(E) minus AUROC(B); the 95% interval includes 0 or lies below it"],
    ["H5", "The overall judgement contains more than simple text features [0.67 against 0.58].", "Paired bootstrap of AUROC(B) minus AUROC(text features) > 0, one sided"],
    ["H6", "Presentation separates the groups about as well as soundness [0.69 against 0.70].", "Paired bootstrap of the difference: 95% interval includes 0"],
    ["H7", "The model recognises fewer than 5% of the papers and never states their fate correctly more often than by chance [0 of 98].", "Share recognised; results repeated without recognised papers"],
  ]),
  gap(),

  h1("5. Analysis"),
  bullet("**Main measure.** AUROC of each score against the editorial decision, with a 95% interval from 2,000 bootstrap resamples of pairs (resampling pairs keeps each rejected paper with its comparison paper)."),
  bullet("**Comparisons.** Differences between methods are computed on the same resamples (paired bootstrap)."),
  bullet("**Significance.** One sided tests at the 5% level for the directional hypotheses H2 and H5; the other hypotheses are judged from the estimates and intervals as stated."),
  bullet("**Exploratory analyses, reported as such.** Results by journal (journals with at least 30 pairs) and by year; the probability guessed from title and abstract only; combinations of methods; agreement between B and E."),
  bullet("**Reporting.** All hypotheses are reported, whether confirmed or not. Any deviation from this plan is listed and explained."),

  h1("6. What the results would mean"),
  p("If H1 and H3 hold while H2 holds, checking claims or the severity of tests does not reproduce the outcome of peer review, while a judgement of the whole paper partly does. If H6 also holds, that judgement rests largely on general signs of quality rather than on specific errors. If H2 fails, the pilot result for the overall judgement was optimistic. If H4 fails in favour of E, a structure based on what reviewers check is worth more than a single judgement after all."),
];

const doc = new Document({
  creator: "PaperChecker evaluation", title: "Preregistration: extended Copernicus corpus",
  styles: {
    default: { document: { run: { font: "Calibri", size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { size: 32, bold: true, font: "Calibri", color: "1F3A5F" } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { size: 25, bold: true, font: "Calibri", color: "1F3A5F" }, paragraph: { outlineLevel: 0 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { margin: { top: 1300, bottom: 1300, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Page ", PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("written", OUT); });
