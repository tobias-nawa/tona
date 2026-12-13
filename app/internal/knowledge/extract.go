// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package knowledge

import (
	"path"
	"regexp"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

const (
	maxEntitiesPerSource = 12
	maxSummaryRunes      = 220
)

var (
	wikiLinkRe   = regexp.MustCompile(`\[\[([^\]|#]+)(?:\|[^\]]+)?\]\]`)
	boldSpanRe   = regexp.MustCompile(`\*\*([^*\n]{2,56})\*\*`)
	personNameRe = regexp.MustCompile(`\b(?:Frau|Herr|Mr\.|Ms\.|Mrs\.|Dr\.)\s+(\p{Lu}[\p{Ll}-]+(?:\s+\p{Lu}[\p{Ll}-]+)?)`)
	systemCodeRe = regexp.MustCompile(`\b([A-Z][A-Za-z]{2,16}-[0-9]{1,4}[A-Za-z0-9-]*)\b`)
)

// Slugify converts a display name into a stable lowercase ASCII slug.
func Slugify(name string) string {
	var b strings.Builder
	prevDash := false
	for _, r := range strings.ToLower(strings.TrimSpace(name)) {
		if fold, ok := foldDiacritic(r); ok {
			b.WriteString(fold)
			prevDash = false
		} else if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			prevDash = false
		} else if !prevDash && b.Len() > 0 {
			b.WriteByte('-')
			prevDash = true
		}
		if b.Len() >= 64 {
			break
		}
	}
	return strings.Trim(b.String(), "-")
}

func foldDiacritic(r rune) (string, bool) {
	switch r {
	case '\u00e4':
		return "ae", true
	case '\u00f6':
		return "oe", true
	case '\u00fc':
		return "ue", true
	case '\u00df':
		return "ss", true
	default:
		return "", false
	}
}

type contribBuilder struct {
	c        SourceContribution
	entIndex map[string]int
	edgeSeen map[string]bool
	blocked  map[string]bool
}

func newContribBuilder(srcKind, bucket, srcID, srcLabel, rev string, blocked map[string]bool) *contribBuilder {
	return &contribBuilder{
		c: SourceContribution{
			SourceKind:      srcKind,
			WatermarkBucket: bucket,
			SourceID:        srcID,
			SourceLabel:     srcLabel,
			Watermark:       rev,
		},
		entIndex: map[string]int{},
		edgeSeen: map[string]bool{},
		blocked:  blocked,
	}
}

func (b *contribBuilder) isBlocked(raw string) bool {
	if len(b.blocked) == 0 {
		return false
	}
	norm := strings.ToLower(strings.TrimSpace(strings.ReplaceAll(raw, "\\", "/")))
	return norm != "" && (b.blocked[norm] || b.blocked[strings.ToLower(path.Base(norm))])
}

func (b *contribBuilder) addEntity(name, kind, summary, excerpt string) string {
	clean := cleanEntityName(name)
	if clean == "" || isNoiseName(clean) || b.isBlocked(clean) {
		return ""
	}
	slug := Slugify(clean)
	if len(slug) < 2 {
		return ""
	}
	normKind := NormalizeKind(kind)
	if idx, ok := b.entIndex[slug]; ok {
		cur := &b.c.Entities[idx]
		if kindPriority(normKind) > kindPriority(cur.Kind) {
			cur.Kind = normKind
		}
		cur.Summary = pickSummary(cur.Summary, clipText(summary, maxSummaryRunes))
		cur.Excerpt = pickSummary(cur.Excerpt, clipText(excerpt, maxSummaryRunes))
		return slug
	}
	if len(b.c.Entities) >= maxEntitiesPerSource {
		return ""
	}
	b.entIndex[slug] = len(b.c.Entities)
	b.c.Entities = append(b.c.Entities, ExtractedEntity{
		Slug:    slug,
		Name:    clean,
		Kind:    normKind,
		Summary: clipText(summary, maxSummaryRunes),
		Excerpt: clipText(excerpt, maxSummaryRunes),
	})
	return slug
}

func (b *contribBuilder) addEdge(fromSlug, toSlug, label string, weight float64) {
	if fromSlug == "" || toSlug == "" || fromSlug == toSlug {
		return
	}
	lbl := strings.TrimSpace(label)
	if lbl == "" {
		lbl = "related to"
	}
	key := fromSlug + "\x00" + toSlug + "\x00" + strings.ToLower(lbl)
	if b.edgeSeen[key] {
		return
	}
	b.edgeSeen[key] = true
	b.c.Edges = append(b.c.Edges, ExtractedEdge{FromSlug: fromSlug, ToSlug: toSlug, Label: lbl, Weight: weight})
}

// ExtractNote builds entities and edges from one shared Markdown note.
func ExtractNote(pagePath, rev, text string, blocked map[string]bool) SourceContribution {
	rawBody := stripFrontmatter(text)
	srcKind := SourceNote
	if looksLikeAudioNote(pagePath, rawBody) {
		srcKind = SourceAudio
	}
	b := newContribBuilder(srcKind, SourceNote, pagePath, pagePath, rev, blocked)
	body := redactBlockedLinks(rawBody, pagePath, b)
	leaf := path.Base(pagePath)
	parent := path.Dir(pagePath)
	if parent == "." {
		parent = ""
	}
	summary := firstProseSnippet(body)
	primary := b.addEntity(leaf, classifyName(leaf, parent), summary, summary)

	extractNoteLinks(b, pagePath, rawBody, primary, summary)
	extractStructuredText(b, body, primary, summary)
	return b.c
}

func redactBlockedLinks(body, pagePath string, b *contribBuilder) string {
	if len(b.blocked) == 0 {
		return body
	}
	segs, err := notes.ParsePage(pagePath)
	clean := notes.RewriteLinks(body, func(dest string) (string, bool) {
		if b.isBlocked(dest) {
			return "", true
		}
		if err == nil {
			if target, ok := notes.Resolve(segs, dest); ok && (b.isBlocked(target) || b.isBlocked(target+".md")) {
				return "", true
			}
		}
		return "", false
	})
	return wikiLinkRe.ReplaceAllStringFunc(clean, func(m string) string {
		sub := wikiLinkRe.FindStringSubmatch(m)
		if len(sub) > 1 && b.isBlocked(strings.TrimSpace(sub[1])) {
			return ""
		}
		return m
	})
}

func extractNoteLinks(b *contribBuilder, pagePath, body, primary, summary string) {
	segs, err := notes.ParsePage(pagePath)
	if err == nil {
		for _, target := range notes.Refs(segs, body) {
			if b.isBlocked(target) || b.isBlocked(target+".md") {
				continue
			}
			tLeaf := path.Base(target)
			tParent := path.Dir(target)
			if tParent == "." {
				tParent = ""
			}
			slug := b.addEntity(tLeaf, classifyName(tLeaf, tParent), summary, "Linked from "+pagePath)
			b.addEdge(primary, slug, "links to", 1.2)
		}
	}
	for _, m := range wikiLinkRe.FindAllStringSubmatch(body, 16) {
		target := strings.TrimSpace(m[1])
		if target == "" || b.isBlocked(target) {
			continue
		}
		slug := b.addEntity(path.Base(target), classifyName(target, ""), summary, "Referenced in "+pagePath)
		b.addEdge(primary, slug, "references", 1.1)
	}
}

// ExtractDocument builds entities and edges from one shared workspace document.
func ExtractDocument(doc documents.Document, rev string, pageTexts []string, blocked map[string]bool) SourceContribution {
	srcKind := SourceDocument
	if strings.HasPrefix(strings.ToLower(doc.Mime), "audio/") || isAudioFilename(doc.OrigName) {
		srcKind = SourceAudio
	}
	label := strings.TrimSpace(doc.Title)
	if label == "" {
		label = strings.TrimSpace(doc.OrigName)
	}
	b := newContribBuilder(srcKind, SourceDocument, doc.ID, label, rev, blocked)
	fullText := strings.Join(pageTexts, "\n")
	excerpt := docSummaryLine(doc, fullText)

	sender := strings.TrimSpace(doc.Sender)
	if sender == "" {
		sender = docFieldSender(doc)
	}
	senderSlug := ""
	if sender != "" {
		senderSlug = b.addEntity(sender, classifyDocParty(sender), excerpt, excerpt)
	}
	docTitle := cleanDocumentTopic(doc)
	docSlug := ""
	if docTitle != "" {
		docSlug = b.addEntity(docTitle, classifyDocumentKind(doc.DocType, docTitle), excerpt, excerpt)
	}
	primary := senderSlug
	if primary == "" {
		primary = docSlug
	}
	if senderSlug != "" && docSlug != "" && senderSlug != docSlug {
		b.addEdge(senderSlug, docSlug, docEdgeLabel(doc.DocType), 1.3)
	}
	for _, tag := range doc.Tags {
		tagSlug := b.addEntity(tag, classifyName(tag, ""), excerpt, excerpt)
		b.addEdge(primary, tagSlug, "tagged", 0.9)
	}
	extractStructuredText(b, fullText, primary, excerpt)
	return b.c
}

// ExtractChat builds entities and edges from the shared messages of one chat.
func ExtractChat(c chats.Chat, rev string, blocked map[string]bool) SourceContribution {
	label := safeChatTitle(c)
	b := newContribBuilder(SourceChat, SourceChat, c.ID, label, rev, blocked)
	var sharedParts []string
	var citations []chats.Citation
	for _, m := range c.Messages {
		if m.IsLocal() || m.Role == chats.RoleCompact {
			continue
		}
		if strings.TrimSpace(m.Content) != "" {
			sharedParts = append(sharedParts, m.Content)
		}
		for _, cit := range m.Citations {
			if !b.isBlocked(cit.ID) && !b.isBlocked(cit.Title) {
				citations = append(citations, cit)
			}
		}
	}
	if len(sharedParts) == 0 {
		return b.c
	}
	joined := strings.Join(sharedParts, "\n")
	excerpt := clipText(sharedParts[0], maxSummaryRunes)
	if len(sharedParts) > 1 {
		excerpt = clipText(sharedParts[0]+" "+sharedParts[1], maxSummaryRunes)
	}
	primary := ""
	if label != "" && !strings.EqualFold(label, chats.DefaultTitle) {
		primary = b.addEntity(label, classifyName(label, ""), excerpt, excerpt)
	}
	for _, cit := range citations {
		name := strings.TrimSpace(cit.Title)
		if name == "" {
			name = path.Base(cit.ID)
		}
		citSlug := b.addEntity(name, classifyName(name, ""), excerpt, "Cited in "+label)
		b.addEdge(primary, citSlug, "cites", 1.2)
	}
	extractStructuredText(b, joined, primary, excerpt)
	return b.c
}

type chatTitleResolver func(chatID string) (string, bool)
type noteTitleResolver func(notePath string) (string, bool)

type sourceUseResolvers struct {
	chat chatTitleResolver
	note noteTitleResolver
}

// ExtractSource builds entities and edges from one shared uploaded or fetched source.
func ExtractSource(src sources.Source, rev, text string, blocked map[string]bool) SourceContribution {
	return extractSource(src, rev, text, blocked, sourceUseResolvers{})
}

func extractSource(src sources.Source, rev, text string, blocked map[string]bool, resolvers sourceUseResolvers) SourceContribution {
	srcKind := SourceFile
	if mt, _ := sources.MediaType(src.Name); mt == "audio" || isAudioFilename(src.Name) {
		srcKind = SourceAudio
	}
	b := newContribBuilder(srcKind, SourceFile, src.ID, src.Name, rev, blocked)
	body := stripFrontmatter(text)
	excerpt := firstProseSnippet(body)
	if excerpt == "" {
		excerpt = src.Name
	}
	title := cleanFilenameTopic(src.Name)
	primary := b.addEntity(title, classifyName(title, ""), excerpt, excerpt)
	extractSourceUses(b, src, primary, excerpt, resolvers)
	extractStructuredText(b, body, primary, excerpt)
	return b.c
}

func extractSourceUses(b *contribBuilder, src sources.Source, primary, excerpt string, resolvers sourceUseResolvers) {
	for _, u := range src.UsedIn {
		uName, ok := resolveSourceUseName(b, u, resolvers)
		if !ok {
			continue
		}
		uSlug := b.addEntity(uName, classifyName(uName, ""), excerpt, "Uses "+src.Name)
		b.addEdge(primary, uSlug, "used in", 1.0)
	}
}

func resolveSourceUseName(b *contribBuilder, u sources.Use, resolvers sourceUseResolvers) (string, bool) {
	if u.Ref == "" || b.isBlocked(u.Ref) {
		return "", false
	}
	uName, ok := resolveUseTitle(u, resolvers)
	if !ok || uName == "" || b.isBlocked(uName) || strings.EqualFold(uName, chats.DefaultTitle) || strings.EqualFold(uName, "Chat") {
		return "", false
	}
	return uName, true
}

func resolveUseTitle(u sources.Use, resolvers sourceUseResolvers) (string, bool) {
	switch u.Kind {
	case "chat":
		if resolvers.chat != nil {
			live, ok := resolvers.chat(u.Ref)
			return strings.TrimSpace(live), ok
		}
		return strings.TrimSpace(u.Title), true
	case "note":
		if resolvers.note != nil {
			live, ok := resolvers.note(u.Ref)
			return strings.TrimSpace(live), ok
		}
	}
	uName := strings.TrimSpace(u.Title)
	if uName == "" {
		uName = path.Base(u.Ref)
	}
	return uName, true
}
