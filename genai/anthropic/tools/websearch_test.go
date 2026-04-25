// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

package tools

import (
	"context"
	"reflect"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/adk/agent"
	"google.golang.org/adk/memory"
	"google.golang.org/adk/model"
	"google.golang.org/adk/session"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/toolconfirmation"
	"google.golang.org/genai"
)

// ProcessRequest must place the tool instance under its name in req.Tools so
// the Anthropic adapter's contributor scan can find it. It must also allocate
// the map when nil — callers rely on this so they don't have to pre-initialise
// LLMRequest.Tools themselves. The instance stored back must be a *WebSearch
// because the adapter needs a stable pointer to deposit per-call results into
// before Run reads them.
func TestWebSearch_ProcessRequest(t *testing.T) {
	t.Run("populates nil Tools map", func(t *testing.T) {
		req := &model.LLMRequest{}
		w := WebSearch{}
		if err := w.ProcessRequest(nil, req); err != nil {
			t.Fatalf("ProcessRequest returned error: %v", err)
		}
		got, ok := req.Tools["web_search"]
		if !ok {
			t.Fatalf("req.Tools[\"web_search\"] missing")
		}
		ws, ok := got.(*WebSearch)
		if !ok {
			t.Fatalf("req.Tools[\"web_search\"] = %T, want *WebSearch", got)
		}
		if ws.results == nil {
			t.Errorf("expected results buffer to be initialised so the adapter can stash search results")
		}
	})

	t.Run("preserves existing entries", func(t *testing.T) {
		req := &model.LLMRequest{Tools: map[string]any{"existing": 42}}
		if err := (WebSearch{}).ProcessRequest(nil, req); err != nil {
			t.Fatalf("ProcessRequest returned error: %v", err)
		}
		if req.Tools["existing"] != 42 {
			t.Errorf("existing entry clobbered: %v", req.Tools["existing"])
		}
		if _, ok := req.Tools["web_search"]; !ok {
			t.Errorf("web_search entry missing")
		}
	})

	t.Run("config fields propagate to the stored instance", func(t *testing.T) {
		req := &model.LLMRequest{}
		w := WebSearch{MaxUses: 7, AllowedDomains: []string{"example.com"}}
		if err := w.ProcessRequest(nil, req); err != nil {
			t.Fatalf("ProcessRequest returned error: %v", err)
		}
		ws := req.Tools["web_search"].(*WebSearch)
		if ws.MaxUses != 7 || !reflect.DeepEqual(ws.AllowedDomains, []string{"example.com"}) {
			t.Errorf("config not propagated: %+v", ws)
		}
	})
}

// stubToolContext is the smallest tool.Context that exercises Run — it returns
// the function call ID we want and an Actions struct Run can mutate. Other
// methods panic so an accidental call is loud rather than silently masked.
type stubToolContext struct {
	context.Context
	id      string
	actions *session.EventActions
}

func (s *stubToolContext) FunctionCallID() string         { return s.id }
func (s *stubToolContext) Actions() *session.EventActions { return s.actions }
func (s *stubToolContext) AgentName() string              { return "" }
func (s *stubToolContext) AppName() string                { return "" }
func (s *stubToolContext) Branch() string                 { return "" }
func (s *stubToolContext) InvocationID() string           { return "" }
func (s *stubToolContext) SessionID() string              { return "" }
func (s *stubToolContext) UserID() string                 { return "" }
func (s *stubToolContext) UserContent() *genai.Content    { return nil }
func (s *stubToolContext) ReadonlyState() session.ReadonlyState {
	panic("ReadonlyState not implemented for test stub")
}
func (s *stubToolContext) State() session.State { panic("State not implemented for test stub") }
func (s *stubToolContext) Artifacts() agent.Artifacts {
	panic("Artifacts not implemented for test stub")
}
func (s *stubToolContext) SearchMemory(context.Context, string) (*memory.SearchResponse, error) {
	panic("SearchMemory not implemented for test stub")
}
func (s *stubToolContext) ToolConfirmation() *toolconfirmation.ToolConfirmation { return nil }
func (s *stubToolContext) RequestConfirmation(string, any) error {
	panic("RequestConfirmation not implemented for test stub")
}

var _ tool.Context = (*stubToolContext)(nil)

// Run must echo whatever the Anthropic adapter buffered for the matching
// tool_use ID. Without this round-trip the FunctionCall surfaced from the
// model would have no FunctionResponse to pair with through the ADK. The
// SkipSummarization side effect is gated on the adapter's
// skipFollowupTurn hint so a mixed-tool turn (web_search + client function)
// still triggers the necessary follow-up LLM call to summarize the other
// tool's output.
func TestWebSearch_Run(t *testing.T) {
	t.Run("lone server-tool turn skips the follow-up summarization call", func(t *testing.T) {
		w := &WebSearch{}
		w.ensureResults()
		want := map[string]any{"results": []map[string]any{{"url": "https://example.com"}}}
		w.StoreServerToolResult("srvtoolu_1", want, true)

		ctx := &stubToolContext{id: "srvtoolu_1", actions: &session.EventActions{}}
		got, err := w.Run(ctx, nil)
		if err != nil {
			t.Fatalf("Run returned error: %v", err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("Run result = %v, want %v", got, want)
		}
		if !ctx.actions.SkipSummarization {
			t.Errorf("expected SkipSummarization=true so the outer loop terminates after the response event")
		}
	})

	t.Run("mixed turn must NOT skip summarization so other tools still get a turn", func(t *testing.T) {
		w := &WebSearch{}
		w.ensureResults()
		w.StoreServerToolResult("srvtoolu_1", map[string]any{"results": []map[string]any{}}, false)

		ctx := &stubToolContext{id: "srvtoolu_1", actions: &session.EventActions{}}
		if _, err := w.Run(ctx, nil); err != nil {
			t.Fatalf("Run returned error: %v", err)
		}
		if ctx.actions.SkipSummarization {
			t.Errorf("SkipSummarization was set on a mixed turn — would silently drop the other tool's summarization")
		}
	})

	t.Run("missing buffer reports a structured error so the trace is meaningful", func(t *testing.T) {
		w := &WebSearch{}
		w.ensureResults()
		ctx := &stubToolContext{id: "srvtoolu_missing", actions: &session.EventActions{}}
		got, err := w.Run(ctx, nil)
		if err != nil {
			t.Fatalf("Run returned error: %v", err)
		}
		if got["error"] == nil {
			t.Errorf("expected structured error when no buffered result, got %v", got)
		}
	})
}

// Declaration must produce a non-nil function declaration so the ADK can
// type-assert *WebSearch to its FunctionTool interface and dispatch Run. The
// declaration itself is metadata-only — it never reaches Anthropic, because
// ProcessRequest skips PackTool for server-side tools.
func TestWebSearch_Declaration(t *testing.T) {
	w := &WebSearch{}
	d := w.Declaration()
	if d == nil {
		t.Fatalf("Declaration is nil")
	}
	if d.Name != "web_search" {
		t.Errorf("Declaration.Name = %q, want web_search", d.Name)
	}
}

// AnthropicToolParam must build the OfWebSearchTool20250305 variant and
// forward every configuration field. Zero-valued fields must stay unset so
// Anthropic applies its own defaults rather than receiving spurious empties.
func TestWebSearch_AnthropicToolParam(t *testing.T) {
	t.Run("zero value produces an empty WebSearch tool", func(t *testing.T) {
		got := (&WebSearch{}).AnthropicToolParam()
		if got.OfWebSearchTool20250305 == nil {
			t.Fatalf("OfWebSearchTool20250305 is nil")
		}
		p := got.OfWebSearchTool20250305
		if p.MaxUses.Valid() {
			t.Errorf("MaxUses should be unset, got %d", p.MaxUses.Or(0))
		}
		if len(p.AllowedDomains) != 0 || len(p.BlockedDomains) != 0 {
			t.Errorf("expected empty domain lists, got allowed=%v blocked=%v", p.AllowedDomains, p.BlockedDomains)
		}
	})

	t.Run("all fields forwarded", func(t *testing.T) {
		loc := &anthropic.WebSearchTool20250305UserLocationParam{
			City:    anthropic.String("Seattle"),
			Country: anthropic.String("US"),
		}
		w := WebSearch{
			MaxUses:        5,
			AllowedDomains: []string{"example.com"},
			UserLocation:   loc,
		}
		got := w.AnthropicToolParam()
		p := got.OfWebSearchTool20250305
		if p == nil {
			t.Fatalf("OfWebSearchTool20250305 is nil")
		}
		if p.MaxUses.Or(0) != 5 {
			t.Errorf("MaxUses = %d, want 5", p.MaxUses.Or(0))
		}
		if !reflect.DeepEqual(p.AllowedDomains, []string{"example.com"}) {
			t.Errorf("AllowedDomains = %v, want [example.com]", p.AllowedDomains)
		}
		if p.UserLocation.City.Or("") != "Seattle" {
			t.Errorf("UserLocation.City = %q, want %q", p.UserLocation.City.Or(""), "Seattle")
		}
		if p.UserLocation.Country.Or("") != "US" {
			t.Errorf("UserLocation.Country = %q, want %q", p.UserLocation.Country.Or(""), "US")
		}
	})
}

// Metadata methods are plain constants but the contract is public — a rename
// would ripple through anyone registering the tool by name.
func TestWebSearch_Metadata(t *testing.T) {
	w := WebSearch{}
	if got := w.Name(); got != "web_search" {
		t.Errorf("Name() = %q, want %q", got, "web_search")
	}
	if got := w.Description(); got == "" {
		t.Errorf("Description() is empty")
	}
	if w.IsLongRunning() {
		t.Errorf("IsLongRunning() = true, want false")
	}
}
