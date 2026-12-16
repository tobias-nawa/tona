// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"strings"
	"testing"
)

// assertListedNamesAreValidInput is the round-trip property: every list name the server shows
// must be accepted again when a client sends it back.
func assertListedNamesAreValidInput(t *testing.T, res ListResponse) {
	t.Helper()
	for _, td := range res.Todos {
		if td.ListName == "" {
			continue
		}
		if _, err := cleanListName(td.ListName); err != nil {
			t.Fatalf("todo %s lists name %q that cleanListName rejects: %v", td.ID, td.ListName, err)
		}
	}
	for _, l := range res.Lists {
		if _, err := cleanListName(l.Name); err != nil {
			t.Fatalf("list entry %q is rejected as input: %v", l.Name, err)
		}
	}
}

func TestDerivedListNamesStayWithinInputLimit(t *testing.T) {
	st, ns, _ := openTestStore(t)
	long := strings.Repeat("R", 80)
	if _, err := ns.Create("", long, "intro"); err != nil {
		t.Fatal(err)
	}
	if _, err := ns.Create(long, "Child", "- [ ] Call plumber"); err != nil {
		t.Fatal(err)
	}
	res, err := st.List("all", "")
	if err != nil || len(res.Todos) != 1 {
		t.Fatalf("List = (%d todos, %v)", len(res.Todos), err)
	}
	assertListedNamesAreValidInput(t, res)
	listName := res.Todos[0].ListName
	if listName == "" {
		t.Fatal("note todo lost its list")
	}

	// Quick-add into the listed list, move a todo into it, and undo a delete.
	if _, err := st.Create(CreateInput{Title: "buy paint", ListName: listName}); err != nil {
		t.Fatalf("quick-add into derived list: %v", err)
	}
	manual := mustCreateTodo(t, st, CreateInput{Title: "other"})
	if _, err := st.Update(manual.ID, UpdateInput{ListName: &listName}); err != nil {
		t.Fatalf("move into derived list: %v", err)
	}
	noteTodo := res.Todos[0]
	if err := st.Delete(noteTodo.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Restore(noteTodo); err != nil {
		t.Fatalf("restore of note todo with derived list: %v", err)
	}
	// Rows stored before the cap may still carry a long name; Restore must accept the echo.
	if err := st.Delete(manual.ID); err != nil {
		t.Fatal(err)
	}
	legacy := manual
	legacy.ListName = long
	if _, err := st.Restore(legacy); err != nil {
		t.Fatalf("restore echoing an old long list name: %v", err)
	}
}

func TestDocTodoListIsCapped(t *testing.T) {
	long := strings.Repeat("d", 90)
	for _, got := range []string{
		docTodoList(long+"/sub/file.pdf", "invoice"),
		docTodoList("x/"+long+"/file.pdf", "invoice"),
		docTodoList("file.pdf", long),
	} {
		if n := len([]rune(got)); n > MaxListName {
			t.Fatalf("doc list name has %d runes, limit %d", n, MaxListName)
		}
	}
}
