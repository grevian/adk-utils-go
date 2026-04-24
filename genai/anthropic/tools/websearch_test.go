// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

package tools

import (
	"reflect"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/adk/model"
)

// ProcessRequest must place the tool instance under its name in req.Tools so
// the Anthropic adapter's contributor scan can find it. It must also allocate
// the map when nil — callers rely on this so they don't have to pre-initialise
// LLMRequest.Tools themselves.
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
		if _, ok := got.(WebSearch); !ok {
			t.Errorf("req.Tools[\"web_search\"] = %T, want WebSearch", got)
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
}

// AnthropicToolParam must build the OfWebSearchTool20250305 variant and
// forward every configuration field. Zero-valued fields must stay unset so
// Anthropic applies its own defaults rather than receiving spurious empties.
func TestWebSearch_AnthropicToolParam(t *testing.T) {
	t.Run("zero value produces an empty WebSearch tool", func(t *testing.T) {
		got := WebSearch{}.AnthropicToolParam()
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
