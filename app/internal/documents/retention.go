// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
)

// RetentionPolicy configures suggested retention years per document type (#280).
// Years == 0 means keep indefinitely (never flagged past retention). Tona never deletes documents automatically.
type RetentionPolicy struct {
	DocType string `json:"doc_type"`
	Years   int    `json:"years"`
	Note    string `json:"note,omitempty"`
}

// DefaultRetention returns user-editable retention suggestions per document type (#280).
// Statutory retention rules vary by jurisdiction and status (e.g. AO section 147 / BEG IV 2025), so defaults are
// suggestions only and Tona never auto-deletes.
func DefaultRetention() []RetentionPolicy {
	return []RetentionPolicy{
		{DocType: "Tax", Years: 10, Note: "Suggestion only (e.g. AO 147 tax records: 10 years). Never auto-deleted."},
		{DocType: "Invoice", Years: 8, Note: "Suggestion only (AO 147 / BEG IV since 2025: 8 years; some sources recommend 10). Never auto-deleted."},
		{DocType: "Contract", Years: 10, Note: "Suggestion only (keep while active plus limitation period). Never auto-deleted."},
		{DocType: "Letter", Years: 3, Note: "Suggestion only (BGB 195 general 3-year period). Never auto-deleted."},
		{DocType: "Other", Years: 0, Note: "Keep until you decide. Tona never deletes documents automatically."},
	}
}

// RetentionPolicies loads user-configured retention policies or DefaultRetention if none were saved.
func (s *Store) RetentionPolicies() ([]RetentionPolicy, error) {
	var raw string
	err := s.db.QueryRow(`SELECT v FROM document_settings WHERE k = 'retention_policies'`).Scan(&raw)
	if err == sql.ErrNoRows {
		return DefaultRetention(), nil
	}
	if err != nil {
		return nil, err
	}
	var out []RetentionPolicy
	if err := json.Unmarshal([]byte(raw), &out); err != nil || len(out) == 0 {
		return DefaultRetention(), nil
	}
	return out, nil
}

// UpdateRetentionPolicies validates and persists user-edited per-type retention policies (#280).
func (s *Store) UpdateRetentionPolicies(in []RetentionPolicy) ([]RetentionPolicy, error) {
	if len(in) == 0 || len(in) > 32 {
		return nil, errors.New("retention policies must define 1 to 32 document types")
	}
	out := make([]RetentionPolicy, 0, len(in))
	seen := map[string]bool{}
	for _, p := range in {
		dt := strings.TrimSpace(p.DocType)
		if dt == "" || len(dt) > 48 {
			return nil, errors.New("document type name must be 1 to 48 characters")
		}
		low := strings.ToLower(dt)
		if seen[low] {
			return nil, fmt.Errorf("duplicate retention policy for %q", dt)
		}
		seen[low] = true
		if p.Years < 0 || p.Years > 100 {
			return nil, fmt.Errorf("%s: retention years must be 0 to 100", dt)
		}
		out = append(out, RetentionPolicy{DocType: dt, Years: p.Years, Note: strings.TrimSpace(p.Note)})
	}
	raw, err := json.Marshal(out)
	if err != nil {
		return nil, err
	}
	_, err = s.db.Exec(
		`INSERT INTO document_settings(k, v) VALUES('retention_policies', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v`,
		string(raw),
	)
	return out, err
}

// RetainUntil computes the calendar-year-end retention date (YYYY-12-31, per AO section 147 Abs. 4) for a document.
// Returns "" when the policy is 0 (keep indefinitely) or the document has no 4-digit year.
func RetainUntil(docType, docDate string, policies []RetentionPolicy) string {
	if len(docDate) < 4 || !isDigits(docDate[:4]) {
		return ""
	}
	years := retentionYearsFor(docType, policies)
	if years <= 0 {
		return ""
	}
	y, err := strconv.Atoi(docDate[:4])
	if err != nil {
		return ""
	}
	return fmt.Sprintf("%04d-12-31", y+years)
}

func retentionYearsFor(docType string, policies []RetentionPolicy) int {
	if len(policies) == 0 {
		policies = DefaultRetention()
	}
	for _, p := range policies {
		if strings.EqualFold(p.DocType, docType) {
			return p.Years
		}
	}
	for _, p := range policies {
		if strings.EqualFold(p.DocType, "Other") {
			return p.Years
		}
	}
	return 0
}

// IsPastRetention reports whether retainUntil is strictly before today's UTC date.
func IsPastRetention(retainUntil string, now time.Time) bool {
	if retainUntil == "" {
		return false
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	return retainUntil < now.UTC().Format("2006-01-02")
}
