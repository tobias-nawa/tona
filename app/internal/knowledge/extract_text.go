// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"path"
	"strings"
	"unicode"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
)

func extractStructuredText(b *contribBuilder, body, primary, fallbackExcerpt string) {
	if strings.TrimSpace(body) == "" {
		return
	}
	for _, rawLine := range strings.Split(body, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "```") {
			continue
		}
		if handleStructuredLine(b, line, primary) {
			continue
		}
		extractInlineEntities(b, line, primary, fallbackExcerpt)
	}
}

func handleStructuredLine(b *contribBuilder, line, primary string) bool {
	trimmed := strings.TrimLeft(line, "-*• ")
	k, v, ok := strings.Cut(trimmed, ":")
	if !ok {
		return false
	}
	key := strings.ToLower(strings.Trim(strings.TrimSpace(k), "*_` "))
	val := strings.TrimSpace(strings.Trim(v, "*_` "))
	if val == "" || len([]rune(val)) > 96 {
		return false
	}
	kind, edgeLabel, matched := structuredKeyKind(key)
	if !matched {
		return false
	}
	slug := b.addEntity(val, kind, line, line)
	b.addEdge(primary, slug, edgeLabel, 1.3)
	return true
}

func structuredKeyKind(key string) (kind, edgeLabel string, ok bool) {
	switch key {
	case "decision", "decided", "entscheidung", "rule", "policy":
		return KindDecision, "decision", true
	case "contact", "person", "owner", "lead", "ansprechpartner", "author":
		return KindPerson, "contact", true
	case "company", "organization", "org", "client", "customer", "vendor", "sender", "kunde", "unternehmen", "anbieter", "from":
		return KindOrg, "organization", true
	case "system", "project", "tool", "service", "component", "device", "projekt", "produkt":
		return KindSystem, "uses", true
	default:
		return "", "", false
	}
}

func extractInlineEntities(b *contribBuilder, line, primary, fallback string) {
	if strings.HasPrefix(line, "## ") {
		h := strings.TrimSpace(strings.TrimPrefix(line, "## "))
		if h != "" && !isNoiseName(h) && len([]rune(h)) <= 56 {
			slug := b.addEntity(h, classifyName(h, ""), fallback, line)
			b.addEdge(primary, slug, "section", 0.9)
		}
		return
	}
	for _, m := range personNameRe.FindAllString(line, 4) {
		slug := b.addEntity(m, KindPerson, line, line)
		b.addEdge(primary, slug, "contact", 1.1)
	}
	for _, m := range systemCodeRe.FindAllStringSubmatch(line, 4) {
		slug := b.addEntity(m[1], KindSystem, line, line)
		b.addEdge(primary, slug, "mentions", 1.1)
	}
	for _, m := range boldSpanRe.FindAllStringSubmatch(line, 4) {
		cand := strings.TrimSpace(m[1])
		if looksLikeNamedEntity(cand) {
			slug := b.addEntity(cand, classifyName(cand, ""), line, line)
			b.addEdge(primary, slug, "mentions", 1.0)
		}
	}
}

func safeChatTitle(c chats.Chat) string {
	if len(c.Messages) == 0 || !c.Messages[0].IsLocal() {
		return c.Title
	}
	auto := chats.TitleFrom(c.Messages[0].Content)
	if c.Title == auto {
		return ""
	}
	if cleaned, err := chats.CleanTitle(auto); err == nil && c.Title == cleaned {
		return ""
	}
	return c.Title
}

func classifyName(name, parent string) string {
	low := strings.ToLower(strings.TrimSpace(name))
	pLow := strings.ToLower(strings.TrimSpace(parent))
	if hasAnyPrefix(low, "frau ", "herr ", "mr. ", "ms. ", "mrs. ", "dr. ") ||
		hasAnyWord(pLow, "people", "contacts", "team", "personen") {
		return KindPerson
	}
	if hasAnyWord(low, "gmbh", "ag", "se", "inc", "corp", "llc", "ltd", "bank", "finanzamt", "aws", "azure", "ionos", "stadtwerke", "metallbau", "consulting", "services", "insurance") ||
		hasAnyWord(pLow, "customers", "clients", "companies", "vendors", "kunden", "unternehmen") {
		return KindOrg
	}
	if hasAnyWord(low, "decision", "entscheidung", "policy", "rule", "budget", "no cloud", "plan") ||
		hasAnyWord(pLow, "decisions", "rules", "policies") {
		return KindDecision
	}
	if systemCodeRe.MatchString(name) ||
		hasAnyWord(low, "system", "engine", "server", "cloud", "compressor", "kompressor", "platform", "pipeline", "database", "api", "cli", "rust", "app") ||
		hasAnyWord(pLow, "systems", "projects", "manuals", "handbuecher", "tools") {
		return KindSystem
	}
	return KindTopic
}

func classifyDocParty(sender string) string {
	if hasAnyPrefix(strings.ToLower(sender), "frau ", "herr ", "mr. ", "ms. ", "dr. ") {
		return KindPerson
	}
	return KindOrg
}

func classifyDocumentKind(docType, title string) string {
	if strings.EqualFold(docType, "Contract") {
		return KindDecision
	}
	return classifyName(title, "")
}

func docEdgeLabel(docType string) string {
	switch strings.ToLower(strings.TrimSpace(docType)) {
	case "invoice":
		return "invoice"
	case "contract":
		return "contract"
	case "tax":
		return "tax record"
	case "letter":
		return "letter"
	default:
		return "document"
	}
}

func docFieldSender(doc documents.Document) string {
	for _, f := range doc.Fields {
		switch strings.ToLower(f.Key) {
		case "sender", "party", "office", "vendor":
			if strings.TrimSpace(f.Value) != "" {
				return strings.TrimSpace(f.Value)
			}
		}
	}
	return ""
}

func docSummaryLine(doc documents.Document, fullText string) string {
	var parts []string
	if doc.DocType != "" {
		parts = append(parts, doc.DocType)
	}
	if doc.Sender != "" {
		parts = append(parts, "from "+doc.Sender)
	}
	if doc.DocDate != "" {
		parts = append(parts, "dated "+doc.DocDate)
	}
	if doc.Amount != "" {
		amt := doc.Amount
		if doc.Currency != "" {
			amt += " " + doc.Currency
		}
		parts = append(parts, amt)
	}
	meta := strings.Join(parts, ", ")
	snippet := firstProseSnippet(fullText)
	if meta == "" {
		return snippet
	}
	if snippet == "" {
		return meta
	}
	return clipText(meta+". "+snippet, maxSummaryRunes)
}

func cleanDocumentTopic(doc documents.Document) string {
	if t := strings.TrimSpace(doc.Title); t != "" {
		return cleanFilenameTopic(t)
	}
	return cleanFilenameTopic(doc.OrigName)
}

func cleanFilenameTopic(name string) string {
	base := path.Base(strings.ReplaceAll(strings.TrimSpace(name), "\\", "/"))
	ext := path.Ext(base)
	if ext != "" && len(ext) <= 8 {
		base = strings.TrimSuffix(base, ext)
	}
	base = strings.NewReplacer("-", " ", "_", " ").Replace(base)
	return strings.Join(strings.Fields(base), " ")
}

func stripFrontmatter(text string) string {
	norm := strings.ReplaceAll(text, "\r\n", "\n")
	if !strings.HasPrefix(norm, "---\n") {
		return norm
	}
	lines := strings.Split(norm, "\n")
	for i := 1; i < len(lines) && i < 40; i++ {
		t := strings.TrimSpace(lines[i])
		if t == "---" || t == "..." {
			return strings.Join(lines[i+1:], "\n")
		}
	}
	return norm
}

func firstProseSnippet(body string) string {
	var lines []string
	for _, raw := range strings.Split(strings.ReplaceAll(body, "\r\n", "\n"), "\n") {
		t := strings.TrimSpace(raw)
		if t == "" || strings.HasPrefix(t, "#") || strings.HasPrefix(t, "```") || strings.HasPrefix(t, "Filename:") {
			continue
		}
		lines = append(lines, strings.TrimLeft(t, "-*• "))
		if len(strings.Join(lines, " ")) >= maxSummaryRunes {
			break
		}
	}
	return clipText(strings.Join(lines, " "), maxSummaryRunes)
}

func cleanEntityName(raw string) string {
	s := strings.Join(strings.Fields(strings.TrimSpace(raw)), " ")
	s = strings.Trim(s, `"'.,;:!?()[]`)
	runes := []rune(s)
	if len(runes) < 2 {
		return ""
	}
	if len(runes) > 64 {
		s = strings.TrimSpace(string(runes[:64]))
	}
	return s
}

func looksLikeNamedEntity(s string) bool {
	if isNoiseName(s) || strings.ContainsAny(s, "\n\t/\\") {
		return false
	}
	words := strings.Fields(s)
	if len(words) == 0 || len(words) > 5 {
		return false
	}
	for _, r := range words[0] {
		return unicode.IsUpper(r)
	}
	return false
}

func isNoiseName(s string) bool {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "attachments", "notes", "summary", "overview", "todo", "todos", "inbox", "draft", "new chat", "untitled", "other", "general", "date", "total", "amount":
		return true
	}
	return false
}

func looksLikeAudioNote(pagePath, body string) bool {
	low := strings.ToLower(pagePath + "\n" + clipText(body, 200))
	return strings.Contains(low, "audio transcript") ||
		strings.Contains(low, "voice memo") ||
		strings.Contains(low, "transcription") ||
		strings.Contains(low, ".wav") ||
		strings.Contains(low, ".mp3") ||
		strings.Contains(low, ".m4a")
}

func isAudioFilename(name string) bool {
	switch strings.ToLower(path.Ext(name)) {
	case ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm":
		return true
	}
	return false
}

func hasAnyPrefix(s string, prefixes ...string) bool {
	for _, p := range prefixes {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}

func hasAnyWord(s string, words ...string) bool {
	for _, w := range words {
		if strings.Contains(s, w) {
			return true
		}
	}
	return false
}

func clipText(s string, limit int) string {
	flat := strings.Join(strings.Fields(s), " ")
	runes := []rune(flat)
	if len(runes) <= limit {
		return flat
	}
	return strings.TrimSpace(string(runes[:limit-1])) + "…"
}
