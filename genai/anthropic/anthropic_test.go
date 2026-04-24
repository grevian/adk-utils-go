// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

package anthropic

import (
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

// fakeServerTool is a minimal AnthropicServerToolContributor used to assert
// that buildMessageParams forwards server-tool contributions without needing
// to depend on the concrete WebSearch tool.
type fakeServerTool struct {
	param anthropic.ToolUnionParam
}

func (f fakeServerTool) AnthropicToolParam() anthropic.ToolUnionParam { return f.param }

// Anthropic's ToolChoiceUnionParam is a discriminated union with four
// mutually-exclusive variants (OfAuto / OfAny / OfTool / OfNone). We assert
// on the variant pointers directly because the nested Type field uses
// constant.* types whose in-memory zero value is the empty string — their
// real discriminator is injected during marshaling, not at construction.
// Checking the pointer-set pattern matches what GetType() does internally
// and is what the marshaler keys off of.
type toolChoiceVariant int

const (
	variantUnset toolChoiceVariant = iota
	variantAuto
	variantAny
	variantTool
	variantNone
)

// readVariant inspects the ToolChoiceUnionParam and returns which variant
// (if any) is populated. Mirrors the discriminator logic the SDK applies
// during JSON marshaling but avoids going through the marshaler so the test
// stays fast and free of side effects.
func readVariant(tc anthropic.ToolChoiceUnionParam) toolChoiceVariant {
	switch {
	case tc.OfAuto != nil:
		return variantAuto
	case tc.OfAny != nil:
		return variantAny
	case tc.OfTool != nil:
		return variantTool
	case tc.OfNone != nil:
		return variantNone
	default:
		return variantUnset
	}
}

// buildMessageParams must translate genai.ToolConfig.FunctionCallingConfig
// into Anthropic's tool_choice field. Without this, models that drift into
// plain-text replies (the same production symptom that motivated the OpenAI
// adapter fix) cannot be forced into tool-calling mode via the ADK config —
// the setting is silently dropped before it reaches the wire.
func TestBuildMessageParams_ToolChoice(t *testing.T) {
	cases := []struct {
		name         string
		cfg          *genai.GenerateContentConfig
		wantVariant  toolChoiceVariant
		wantToolName string // only checked when wantVariant == variantTool
	}{
		{
			name:        "ModeAuto translates to auto",
			cfg:         &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{Mode: genai.FunctionCallingConfigModeAuto}}},
			wantVariant: variantAuto,
		},
		{
			name:        "ModeNone translates to none",
			cfg:         &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{Mode: genai.FunctionCallingConfigModeNone}}},
			wantVariant: variantNone,
		},
		{
			name:        "ModeAny without allowed names translates to any",
			cfg:         &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{Mode: genai.FunctionCallingConfigModeAny}}},
			wantVariant: variantAny,
		},
		{
			name: "ModeAny with a single allowed name pins to that tool",
			cfg: &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{
				Mode:                 genai.FunctionCallingConfigModeAny,
				AllowedFunctionNames: []string{"my_tool"},
			}}},
			wantVariant:  variantTool,
			wantToolName: "my_tool",
		},
		{
			name: "ModeAny with multiple allowed names falls back to any",
			cfg: &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{
				Mode:                 genai.FunctionCallingConfigModeAny,
				AllowedFunctionNames: []string{"a", "b"},
			}}},
			wantVariant: variantAny,
		},
		{
			name:        "No ToolConfig leaves tool_choice unset",
			cfg:         &genai.GenerateContentConfig{},
			wantVariant: variantUnset,
		},
		{
			name:        "Nil FunctionCallingConfig leaves tool_choice unset",
			cfg:         &genai.GenerateContentConfig{ToolConfig: &genai.ToolConfig{}},
			wantVariant: variantUnset,
		},
	}

	m := &Model{modelName: "test-model"}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Exercise the full path from LLMRequest to SDK params rather than
			// poking at a private helper — keeps the test stable if the mapping
			// is ever refactored into its own function.
			params, err := m.buildMessageParams(&model.LLMRequest{Config: tc.cfg})
			if err != nil {
				t.Fatalf("buildMessageParams returned error: %v", err)
			}

			if got := readVariant(params.ToolChoice); got != tc.wantVariant {
				t.Errorf("ToolChoice variant = %d, want %d", got, tc.wantVariant)
			}

			if tc.wantVariant == variantTool {
				if params.ToolChoice.OfTool == nil {
					t.Fatalf("expected OfTool to be set")
				}
				if got := params.ToolChoice.OfTool.Name; got != tc.wantToolName {
					t.Errorf("ToolChoice.OfTool.Name = %q, want %q", got, tc.wantToolName)
				}
			}
		})
	}
}

// buildMessageParams must pick up AnthropicServerToolContributor instances
// from req.Tools and append their native params alongside any function tools
// that came through req.Config.Tools. Without this, server-side tools
// (web_search, bash, ...) cannot reach the wire even though ADK dispatches
// ProcessRequest on them.
func TestBuildMessageParams_ServerToolContributors(t *testing.T) {
	webSearchParam := anthropic.ToolUnionParam{
		OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{
			MaxUses: anthropic.Int(3),
		},
	}

	t.Run("contributor-only request produces a single server tool", func(t *testing.T) {
		m := &Model{modelName: "test-model"}
		params, err := m.buildMessageParams(&model.LLMRequest{
			Config: &genai.GenerateContentConfig{},
			Tools:  map[string]any{"web_search": fakeServerTool{param: webSearchParam}},
		})
		if err != nil {
			t.Fatalf("buildMessageParams returned error: %v", err)
		}
		if got := len(params.Tools); got != 1 {
			t.Fatalf("len(params.Tools) = %d, want 1", got)
		}
		if params.Tools[0].OfWebSearchTool20250305 == nil {
			t.Fatalf("expected OfWebSearchTool20250305 to be set on params.Tools[0]")
		}
		if got := params.Tools[0].OfWebSearchTool20250305.MaxUses.Or(0); got != 3 {
			t.Errorf("MaxUses = %d, want 3", got)
		}
	})

	t.Run("function tools and server tools coexist with deterministic order", func(t *testing.T) {
		m := &Model{modelName: "test-model"}
		params, err := m.buildMessageParams(&model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{{
					Name:        "my_func",
					Description: "does a thing",
				}}}},
			},
			// Two contributors so we can exercise the sort. "a_search" must
			// precede "z_search" in the output regardless of map ordering.
			Tools: map[string]any{
				"z_search": fakeServerTool{param: anthropic.ToolUnionParam{
					OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{MaxUses: anthropic.Int(9)},
				}},
				"a_search": fakeServerTool{param: anthropic.ToolUnionParam{
					OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{MaxUses: anthropic.Int(1)},
				}},
			},
		})
		if err != nil {
			t.Fatalf("buildMessageParams returned error: %v", err)
		}
		if got := len(params.Tools); got != 3 {
			t.Fatalf("len(params.Tools) = %d, want 3", got)
		}
		if params.Tools[0].OfTool == nil || params.Tools[0].OfTool.Name != "my_func" {
			t.Errorf("expected params.Tools[0] to be OfTool(my_func), got %+v", params.Tools[0])
		}
		if ws := params.Tools[1].OfWebSearchTool20250305; ws == nil || ws.MaxUses.Or(0) != 1 {
			t.Errorf("expected params.Tools[1] to be a_search (MaxUses=1), got %+v", params.Tools[1])
		}
		if ws := params.Tools[2].OfWebSearchTool20250305; ws == nil || ws.MaxUses.Or(0) != 9 {
			t.Errorf("expected params.Tools[2] to be z_search (MaxUses=9), got %+v", params.Tools[2])
		}
	})

	t.Run("non-contributor values in req.Tools are ignored", func(t *testing.T) {
		m := &Model{modelName: "test-model"}
		params, err := m.buildMessageParams(&model.LLMRequest{
			Config: &genai.GenerateContentConfig{},
			Tools:  map[string]any{"plain": struct{}{}},
		})
		if err != nil {
			t.Fatalf("buildMessageParams returned error: %v", err)
		}
		if len(params.Tools) != 0 {
			t.Errorf("len(params.Tools) = %d, want 0", len(params.Tools))
		}
	})
}
