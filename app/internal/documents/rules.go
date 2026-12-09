// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"
)

// Rule is a user-readable, user-editable rule learned from document corrections (#283, #656).
type Rule struct {
	ID          string   `json:"id"`
	MatchSender string   `json:"match_sender"`
	MatchText   string   `json:"match_text,omitempty"`
	SetDocType  string   `json:"set_doc_type,omitempty"`
	SetSender   string   `json:"set_sender,omitempty"`
	SetFolder   string   `json:"set_folder,omitempty"`
	AddTags     []string `json:"add_tags"`
	Summary     string   `json:"summary"`
	HitCount    int      `json:"hit_count"`
	CreatedAt   string   `json:"created_at"`
	UpdatedAt   string   `json:"updated_at"`
}

// Rules returns all saved correction rules ordered by most used and most recently updated.
func (s *Store) Rules() ([]Rule, error) {
	rows, err := s.db.Query(`SELECT id, match_sender, match_text, set_doc_type, set_sender, set_folder, add_tags_json,
		hit_count, created_at, updated_at FROM document_rules ORDER BY hit_count DESC, updated_at DESC, id ASC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []Rule{}
	for rows.Next() {
		r, err := scanRule(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, rows.Err()
}

// SaveRule validates and creates or updates a learned rule (#283, #656).
func (s *Store) SaveRule(in Rule) (Rule, error) {
	r := normalizeRule(in)
	if r.SetFolder != "" {
		clean, err := SanitizeFolderPath(r.SetFolder)
		if err != nil {
			return Rule{}, err
		}
		r.SetFolder = clean
	}
	if r.MatchSender == "" && r.MatchText == "" {
		return Rule{}, errors.New("rule must match a sender or text")
	}
	if r.SetDocType == "" && r.SetSender == "" && r.SetFolder == "" && len(r.AddTags) == 0 {
		return Rule{}, errors.New("rule must set a document type, sender, folder, or tag")
	}
	now := time.Now().UTC().Format(time.RFC3339)
	if r.ID == "" {
		r.ID = newRuleID()
		r.CreatedAt = now
	}
	r.UpdatedAt = now
	tagsJSON, _ := json.Marshal(r.AddTags)
	_, err := s.db.Exec(`INSERT INTO document_rules(
		id, match_sender, match_text, set_doc_type, set_sender, set_folder, add_tags_json, hit_count, created_at, updated_at
	) VALUES(?,?,?,?,?,?,?,?,?,?)
	ON CONFLICT(id) DO UPDATE SET
		match_sender=excluded.match_sender, match_text=excluded.match_text,
		set_doc_type=excluded.set_doc_type, set_sender=excluded.set_sender,
		set_folder=excluded.set_folder, add_tags_json=excluded.add_tags_json, updated_at=excluded.updated_at`,
		r.ID, r.MatchSender, r.MatchText, r.SetDocType, r.SetSender, r.SetFolder, string(tagsJSON), r.HitCount, r.CreatedAt, r.UpdatedAt)
	if err != nil {
		return Rule{}, err
	}
	r.Summary = formatRuleSummary(r)
	return r, nil
}

// DeleteRule deletes one learned rule by id.
func (s *Store) DeleteRule(id string) error {
	res, err := s.db.Exec(`DELETE FROM document_rules WHERE id = ?`, id)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return ErrNotFound
	}
	return nil
}

// learnRuleFromCorrection records or updates a rule whenever the user edits type, sender, folder, or tags (#283, #656).
func (s *Store) learnRuleFromCorrection(prev, next Document) {
	folderChanged := strings.TrimSpace(prev.Folder) != strings.TrimSpace(next.Folder) && strings.TrimSpace(next.Folder) != ""
	if !hasRuleCorrection(prev, next, folderChanged) {
		return
	}
	matchSender := firstNonEmpty(prev.Sender, next.Sender)
	if matchSender == "" {
		return
	}
	r := s.findRuleBySender(matchSender)
	r.MatchSender = matchSender
	applyRuleFields(&r, next, folderChanged)
	_, _ = s.SaveRule(r)
}

func hasRuleCorrection(prev, next Document, folderChanged bool) bool {
	typeChanged := !strings.EqualFold(prev.DocType, next.DocType) && next.DocType != "" && next.DocType != "Other"
	senderChanged := strings.TrimSpace(prev.Sender) != strings.TrimSpace(next.Sender) && strings.TrimSpace(next.Sender) != ""
	tagsChanged := !equalStringSlices(prev.Tags, next.Tags) && len(next.Tags) > 0
	return typeChanged || senderChanged || folderChanged || tagsChanged
}

func applyRuleFields(r *Rule, next Document, folderChanged bool) {
	if next.DocType != "" && next.DocType != "Other" {
		r.SetDocType = next.DocType
	}
	if sender := strings.TrimSpace(next.Sender); sender != "" {
		r.SetSender = sender
	}
	if folder := strings.TrimSpace(next.Folder); folder != "" && (folderChanged || r.SetFolder == "") {
		r.SetFolder = folder
	}
	if len(next.Tags) > 0 {
		r.AddTags = cleanList(next.Tags)
	}
}

func (s *Store) findRuleBySender(matchSender string) Rule {
	row := s.db.QueryRow(`SELECT id, match_sender, match_text, set_doc_type, set_sender, set_folder, add_tags_json,
		hit_count, created_at, updated_at FROM document_rules
		WHERE LOWER(match_sender) = LOWER(?) AND match_text = '' LIMIT 1`, matchSender)
	r, err := scanRule(row)
	if errors.Is(err, sql.ErrNoRows) || err != nil {
		return Rule{AddTags: []string{}}
	}
	return r
}

// applyLearnedRules applies any matching user-learned rules as proposals during ingest (#283, #656).
func (s *Store) applyLearnedRules(d *Document, raw map[string]string, fullText string) {
	rules, err := s.Rules()
	if err != nil || len(rules) == 0 {
		return
	}
	curSender := strings.ToLower(strings.TrimSpace(firstNonEmpty(raw["sender"], raw["office"], raw["party"], d.Sender)))
	lowText := strings.ToLower(fullText)
	for _, r := range rules {
		if !ruleMatches(r, curSender, lowText) {
			continue
		}
		if r.SetDocType != "" {
			d.DocType = r.SetDocType
		}
		if r.SetSender != "" {
			d.Sender = r.SetSender
			setSenderInRaw(d.DocType, raw, r.SetSender)
		}
		if r.SetFolder != "" {
			d.Folder = r.SetFolder
		}
		if len(r.AddTags) > 0 {
			d.Tags = cleanList(append(d.Tags, r.AddTags...))
		}
		_, _ = s.db.Exec(`UPDATE document_rules SET hit_count = hit_count + 1 WHERE id = ?`, r.ID)
	}
}

func ruleMatches(r Rule, curSender, lowText string) bool {
	if r.MatchSender != "" {
		want := strings.ToLower(r.MatchSender)
		if curSender != want && !strings.Contains(curSender, want) && !strings.Contains(lowText, want) {
			return false
		}
	}
	if r.MatchText != "" && !strings.Contains(lowText, strings.ToLower(r.MatchText)) {
		return false
	}
	return true
}

func setSenderInRaw(docType string, raw map[string]string, sender string) {
	switch strings.ToLower(docType) {
	case "tax":
		raw["office"] = sender
	case "contract":
		raw["party"] = sender
	default:
		raw["sender"] = sender
	}
}

func normalizeRule(in Rule) Rule {
	in.ID = strings.TrimSpace(in.ID)
	in.MatchSender = strings.TrimSpace(in.MatchSender)
	in.MatchText = strings.TrimSpace(in.MatchText)
	in.SetDocType = strings.TrimSpace(in.SetDocType)
	in.SetSender = strings.TrimSpace(in.SetSender)
	in.SetFolder = strings.TrimSpace(in.SetFolder)
	in.AddTags = cleanList(in.AddTags)
	return in
}

func formatRuleSummary(r Rule) string {
	var conds []string
	if r.MatchSender != "" {
		conds = append(conds, fmt.Sprintf("sender matches %q", r.MatchSender))
	}
	if r.MatchText != "" {
		conds = append(conds, fmt.Sprintf("text contains %q", r.MatchText))
	}
	var acts []string
	if r.SetFolder != "" {
		acts = append(acts, "Folder: "+r.SetFolder)
	}
	if r.SetDocType != "" {
		acts = append(acts, "Type: "+r.SetDocType)
	}
	if r.SetSender != "" {
		acts = append(acts, "Sender: "+r.SetSender)
	}
	if len(r.AddTags) > 0 {
		acts = append(acts, "Tags: "+strings.Join(r.AddTags, ", "))
	}
	return fmt.Sprintf("If %s -> %s", strings.Join(conds, " and "), strings.Join(acts, ", "))
}

func scanRule(sc scanner) (Rule, error) {
	var r Rule
	var tagsJSON string
	err := sc.Scan(&r.ID, &r.MatchSender, &r.MatchText, &r.SetDocType, &r.SetSender, &r.SetFolder, &tagsJSON,
		&r.HitCount, &r.CreatedAt, &r.UpdatedAt)
	if err != nil {
		return Rule{}, err
	}
	_ = json.Unmarshal([]byte(tagsJSON), &r.AddTags)
	if r.AddTags == nil {
		r.AddTags = []string{}
	}
	r.Summary = formatRuleSummary(r)
	return r, nil
}

func equalStringSlices(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func newRuleID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return "rule_" + hex.EncodeToString(b[:])
}
