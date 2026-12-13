// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package web

import (
	"crypto/sha256"
	"encoding/hex"
	"io/fs"
	"regexp"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/i18n"
)

// Embedded UI fonts under the SIL Open Font License 1.1:
// - IBM Plex Sans from github.com/IBM/plex release @ibm/plex-sans@1.3.6 (complete woff2 + LICENSE.txt).
// - JetBrains Mono from github.com/google/fonts at commit 5026800714d07231937d92eb4cceabf06e05d74e.
var fonts = map[string]string{
	"fonts/IBMPlexSans-Regular.woff2":  "78efbe80177406a1b80d5925e706e3366290bf0d5309d7b0bd2d7f0d607f3c4c",
	"fonts/IBMPlexSans-Medium.woff2":   "0497fab52b9c10f9efbec00be509b16d449a1e277098f03af929ef1e7cbddb54",
	"fonts/IBMPlexSans-SemiBold.woff2": "0fe2655c3c88b0b4c578b0046333fde7fb60d18419b9d07b4a1e115ac893e7f6",
	"fonts/IBMPlexSans-Bold.woff2":     "0ee7512b5d3b040fe7c0b874df0965b357777d3929f627dfea202ff63834d05d",
	"fonts/OFL-IBMPlexSans.txt":        "37784b44044a4ffd9256702b7c0982c37e5c8887ba90c6dca0479aea93dc898d",
	"fonts/JetBrainsMono.ttf":          "48715a42ec242c21e9f02692891e147d022299a52e48d5e413e1a942193ffeda",
	"fonts/OFL-JetBrainsMono.txt":      "b2fe5e8987594e9ffd1d2ca52a2f5d73eb8335243893c5d6254b5ad69269591d",
}

func TestFontsAreThePinnedFiles(t *testing.T) {
	for name, want := range fonts {
		data, err := fs.ReadFile(Files, name)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(data)
		if got := hex.EncodeToString(sum[:]); got != want {
			t.Errorf("%s: sha256 %s, want %s", name, got, want)
		}
	}
}

// The CSP forbids inline code and other origins; these checks catch a page that would break under it or reach out.
func TestNoInlineCodeOrRemoteResources(t *testing.T) {
	inline := regexp.MustCompile(`(?i)<script(?:\s[^>]*)?>\s*[^<\s]|\son[a-z]+\s*=|\sstyle\s*=|javascript:`)
	remote := regexp.MustCompile(`(?i)(?:src|href)\s*=\s*"(?:https?:)?//|url\(\s*["']?(?:https?:)?//|@import`)
	sink := regexp.MustCompile(`\.(?:innerHTML|outerHTML)\s*=|insertAdjacentHTML|document\.write|\beval\(|new Function\(`)
	err := fs.WalkDir(Files, ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || strings.HasPrefix(path, "fonts/") {
			return err
		}
		data, err := fs.ReadFile(Files, path)
		if err != nil {
			return err
		}
		text := string(data)
		if strings.HasSuffix(path, ".html") && inline.MatchString(text) {
			t.Errorf("%s: inline script, handler or style", path)
		}
		if remote.MatchString(text) {
			t.Errorf("%s: loads from another origin", path)
		}
		if strings.HasSuffix(path, ".js") && sink.MatchString(text) {
			t.Errorf("%s: writes markup or evaluates strings", path)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestHTMLI18nKeysExistInCatalog(t *testing.T) {
	cat, err := i18n.Default()
	if err != nil {
		t.Fatal(err)
	}
	_, en := cat.Resolve("en")
	data, err := fs.ReadFile(Files, "index.html")
	if err != nil {
		t.Fatal(err)
	}
	attrRe := regexp.MustCompile(`data-i18n(?:-[a-z]+)?="([^"]+)"`)
	matches := attrRe.FindAllStringSubmatch(string(data), -1)
	if len(matches) == 0 {
		t.Fatal("index.html has no data-i18n attributes")
	}
	for _, m := range matches {
		key := m[1]
		if _, ok := en[key]; !ok {
			t.Errorf("index.html references unknown i18n key %q", key)
		}
	}
}

func TestNotesLoadAndVersionsHaveSequenceGuards(t *testing.T) {
	notesRaw, err := fs.ReadFile(Files, "js/notes.js")
	if err != nil {
		t.Fatal(err)
	}
	notesSrc := string(notesRaw)
	for _, want := range []string{
		"this.loadSeq = 0;",
		"this.versionsSeq = 0;",
		"const seq = ++this.loadSeq;",
		"if (seq !== this.loadSeq) return;",
		"const seq = ++this.versionsSeq;",
	} {
		if !strings.Contains(notesSrc, want) {
			t.Errorf("js/notes.js missing sequence guard snippet %q", want)
		}
	}
	histRaw, err := fs.ReadFile(Files, "js/notes-history.js")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(histRaw), "if (this.pagePath === path)") {
		t.Errorf("js/notes-history.js missing pagePath guard around cache write")
	}
}

func TestWebUISavePreservationAndSequenceGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/notes.js",
			snippets: []string{
				"render(preserveEditor = false)",
				"if (!preserveEditor) $(\"note-editor\").value = p.text;",
				"const savedText = $(\"note-editor\").value;",
				"const loadSeq = this.loadSeq;",
				"if (loadSeq !== this.loadSeq || !this.page || this.page.path !== path) return false;",
				"const currentText = $(\"note-editor\").value;",
			},
		},
		{
			file: "js/documents.js",
			snippets: []string{
				"this.openSeq = 0;",
				"const seq = ++this.openSeq;",
				"if (seq !== this.openSeq) return;",
			},
		},
		{
			file: "js/sources.js",
			snippets: []string{
				"this.pickSeq = 0;",
				"const seq = ++this.pickSeq;",
				"if (seq !== this.pickSeq) return;",
			},
		},
		{
			file: "js/todos.js",
			snippets: []string{
				"this.refreshSeq = 0;",
				"const seq = ++this.refreshSeq;",
				"if (seq !== this.refreshSeq) return;",
			},
		},
		{
			file: "js/graph.js",
			snippets: []string{
				"this.selectSeq = 0;",
				"const seq = ++this.selectSeq;",
				"if (seq !== this.selectSeq || this.selectedID !== nextID) return;",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit977WebUIGuardsAndGraphI18n(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/notes.js",
			snippets: []string{
				"if (!(await this.settle()) || this.dirty) return;",
				"const seq = this.loadSeq, targetPath = this.page ? this.page.path : \"\";",
			},
		},
		{
			file: "js/main.js",
			snippets: []string{
				"const seq = ++openSeq;",
				"list.upsert(chat);",
				"if (seq !== openSeq) {",
			},
		},
		{
			file: "js/chat.js",
			snippets: []string{
				"if (!id || gen !== this.switchGen) {",
			},
		},
		{
			file: "js/sources.js",
			snippets: []string{
				"this.loadSeq = 0;",
				"const seq = ++this.loadSeq;",
				"if (seq !== this.loadSeq) return;",
			},
		},
		{
			file: "js/graph-layout.js",
			snippets: []string{
				"export function kindLabel(kind)",
				"export function sourceKindLabel(kind)",
				"knowledge.source_count_one",
				"knowledge.edge_related",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit987WebUIRaceGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/documents-detail.js",
			snippets: []string{
				"const docId = this.doc.id;",
				"if (this.doc?.id === docId) this.editing = false;",
				"undoDocId: docId",
				"if (this.doc?.id === docId) {",
				"if (this.doc?.id === docId) this.doc = res.document || null;",
				"if (this.doc?.id === docId) this.clear();",
			},
		},
		{
			file: "js/dialogs.js",
			snippets: []string{
				"const id = getCurrent();",
				"list.drop(id);",
				"if (getCurrent() === id) {",
			},
		},
		{
			file: "js/main.js",
			snippets: []string{
				"if (meta.id === current) {",
			},
		},
		{
			file: "js/graph.js",
			snippets: []string{
				"const targetID = this.selectedID;",
				"const seq = this.selectSeq;",
				"if (this.selectedID === targetID && seq === this.selectSeq && this.detail && res.entity)",
			},
		},
		{
			file: "js/sources.js",
			snippets: []string{
				"const srcId = this.src.id;",
				"const seq = this.pickSeq;",
				"if (this.selected === srcId && seq === this.pickSeq)",
			},
		},
		{
			file: "js/batch-jobs.js",
			snippets: []string{
				"this.reportSeq = 0;",
				"const seq = ++this.reportSeq;",
				"const filter = this.reportFilter;",
				"if (seq !== this.reportSeq || this.selectedID !== id || this.reportFilter !== filter)",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit987WebUIChatAndCanvasI18n(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/chat-compact.js",
			snippets: []string{
				"chat.compact_summarizing",
				"chat.compact_too_long",
				"chat.compact_too_long_lookback",
				"chat.compact_earlier_summarized",
			},
		},
		{
			file: "js/chat-queue.js",
			snippets: []string{
				"chat.queue_attachment",
				"chat.queue_more",
			},
		},
		{
			file: "js/canvas-chart-dialog.js",
			snippets: []string{
				"canvas.chart_choose_spreadsheet",
				"canvas.chart_choose_spreadsheet_error",
				"canvas.insert_chart_new_page",
				"canvas.chart_default_title",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit997WebUIRaceGuards(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/scheduled.js",
			snippets: []string{
				"this.parseSeq = new WeakMap();",
				"const seq = this.nextParseSeq(target);",
				"if (this.parseSeq.get(target) !== seq) return;",
			},
		},
		{
			file: "js/audio-transcript.js",
			snippets: []string{
				"this.runSeq = 0;",
				"const seq = ++this.runSeq;",
				"if (seq !== this.runSeq || this.file !== file)",
				"if (seq === this.runSeq && this.file === file)",
			},
		},
		{
			file: "js/canvas.js",
			snippets: []string{
				"this.sourceSeq = 0;",
				"this.chartHelper.cancelPendingLoads();",
				"const seq = ++this.sourceSeq;",
				"if (seq !== this.sourceSeq || $(\"wgt-type\").value !== type)",
			},
		},
		{
			file: "js/canvas-chart-dialog.js",
			snippets: []string{
				"this.sourceSeq = 0;",
				"this.sheetSeq = 0;",
				"cancelPendingLoads()",
				"if (seq !== this.sourceSeq || $(\"wgt-type\").value !== \"chart\")",
				"if (seq !== this.sheetSeq || $(\"wgt-type\").value !== \"chart\" || $(\"wgt-source\").value !== sourceId)",
			},
		},
		{
			file: "js/model-card.js",
			snippets: []string{
				"await modelsApi.preview(this.r.model.id);",
				"await modelsApi.install(this.r.model.id);",
				"const { job } = await modelsApi.job();",
				"if (this.stopped)",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit997WebUICanvasAndCalcI18n(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/canvas-view.js",
			snippets: []string{
				"export function typeName(type)",
				"canvas.type_text",
				"canvas.type_table",
				"canvas.type_keypoints",
			},
		},
		{
			file: "js/canvas-codec.js",
			snippets: []string{
				"export function widgetHint(type)",
				"canvas.hint_table",
				"canvas.err_table_header",
				"canvas.err_transcript_line",
			},
		},
		{
			file: "js/calc-eval.js",
			snippets: []string{
				"calc.err_div_zero",
				"calc.err_not_finite",
				"calc.err_unknown_func",
				"calc.err_missing_paren",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

func TestAudit1007WebUIRacesDictationAndI18n(t *testing.T) {
	checks := []fileSnippetCheck{
		{
			file: "js/backup.js",
			snippets: []string{
				"this.verifySeq = 0;",
				"this.verifiedTarget = null;",
				"const seq = ++this.verifySeq;",
				"if (seq !== this.verifySeq || !$(\"backup-restore-dialog\").open) return;",
				"const ok = Boolean(res && res.db_checks_ok);",
				"if (!this.verified || !this.targetsMatch(this.verifiedTarget, target))",
			},
		},
		{
			file: "js/todos-plan.js",
			snippets: []string{
				"this.seq = 0;",
				"cancel() {",
				"const seq = ++this.seq;",
				"await this.loadTasks(seq);",
				"if (seq !== this.seq || $(\"todo-plan-workspace\")?.hidden) return;",
				"if (seq === this.seq) {",
			},
		},
		{
			file: "js/documents-reorg.js",
			snippets: []string{
				"this.seq = 0;",
				"close() {",
				"const seq = ++this.seq;",
				"if (seq !== this.seq || $(\"doc-reorg-workspace\")?.hidden) return;",
				"if (seq === this.seq) {",
			},
		},
		{
			file: "js/scheduled-approval.js",
			snippets: []string{
				"let historySeq = 0;",
				"const seq = ++historySeq;",
				"if (seq !== historySeq || !dlg.open) return;",
			},
		},
		{
			file: "js/audio-dictate.js",
			snippets: []string{
				"this.state = \"starting\";",
				"if (this.state !== \"starting\") {",
				"this.button.disabled = starting || busy || !canRecordAudio();",
			},
		},
		{
			file: "js/audio-wav.js",
			snippets: []string{
				"this.startSeq = 0;",
				"const seq = ++this.startSeq;",
				"if (seq !== this.startSeq) {",
				"audio.err_mic_unavailable",
				"audio.err_mic_permission",
				"audio.err_mic_access",
				"audio.err_recorder_unsupported",
				"audio.err_no_active_recording",
				"audio.err_no_audio_recorded",
			},
		},
		{
			file: "js/documents-chat.js",
			snippets: []string{
				"docs.chat_default_title",
				"docs.chat_opened_fallback",
			},
		},
	}
	assertEmbeddedFileSnippets(t, checks)
}

type fileSnippetCheck struct {
	file     string
	snippets []string
}

func assertEmbeddedFileSnippets(t *testing.T, checks []fileSnippetCheck) {
	t.Helper()
	for _, tc := range checks {
		raw, err := fs.ReadFile(Files, tc.file)
		if err != nil {
			t.Fatal(err)
		}
		src := string(raw)
		for _, want := range tc.snippets {
			if !strings.Contains(src, want) {
				t.Errorf("%s missing guard snippet %q", tc.file, want)
			}
		}
	}
}
