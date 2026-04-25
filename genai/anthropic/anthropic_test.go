// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

package anthropic

import (
	"encoding/json"
	"reflect"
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

// fakeServerToolWithReceiver also captures results forwarded by the adapter so
// tests can assert that web_search_tool_result blocks are routed to the right
// tool instance keyed off the tool_use ID.
type fakeServerToolWithReceiver struct {
	fakeServerTool
	stored        map[string]map[string]any
	skipFollowups map[string]bool
}

func (f *fakeServerToolWithReceiver) StoreServerToolResult(toolUseID string, result map[string]any, skipFollowupTurn bool) {
	if f.stored == nil {
		f.stored = map[string]map[string]any{}
		f.skipFollowups = map[string]bool{}
	}
	f.stored[toolUseID] = result
	f.skipFollowups[toolUseID] = skipFollowupTurn
}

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

// unmarshalMessage builds an anthropic.Message from a JSON literal — the SDK's
// content union sets its variant during UnmarshalJSON based on the discriminator
// field, so this is the supported way to construct one in tests without
// reaching into unexported state.
func unmarshalMessage(t *testing.T, body string) *anthropic.Message {
	t.Helper()
	var msg anthropic.Message
	if err := json.Unmarshal([]byte(body), &msg); err != nil {
		t.Fatalf("unmarshal anthropic.Message: %v", err)
	}
	return &msg
}

// convertResponse must surface server_tool_use blocks as FunctionCall parts so
// the ADK can dispatch them through its normal tool flow (events, traces,
// callbacks). Without this, conversations that use Anthropic's server-side
// tools are missing the call/response pair and become hard to follow.
func TestConvertResponse_ServerToolUseBlock(t *testing.T) {
	body := `{
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-test",
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 1, "output_tokens": 2},
		"content": [
			{"type": "text", "text": "let me look that up"},
			{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "weather seattle"}}
		]
	}`
	msg := unmarshalMessage(t, body)

	m := &Model{modelName: "test-model"}
	resp, err := m.convertResponse(&model.LLMRequest{}, msg)
	if err != nil {
		t.Fatalf("convertResponse returned error: %v", err)
	}

	var fc *genai.FunctionCall
	for _, p := range resp.Content.Parts {
		if p.FunctionCall != nil {
			fc = p.FunctionCall
		}
	}
	if fc == nil {
		t.Fatalf("no FunctionCall part emitted, parts=%+v", resp.Content.Parts)
	}
	if fc.ID != "srvtoolu_1" {
		t.Errorf("FunctionCall.ID = %q, want %q", fc.ID, "srvtoolu_1")
	}
	if fc.Name != "web_search" {
		t.Errorf("FunctionCall.Name = %q, want %q", fc.Name, "web_search")
	}
	if got := fc.Args["query"]; got != "weather seattle" {
		t.Errorf("FunctionCall.Args[query] = %v, want %q", got, "weather seattle")
	}
}

// convertResponse must hand the web_search_tool_result payload to the matching
// tool instance in req.Tools so its Run method can echo it back to the ADK as
// a FunctionResponse. Without the receiver hookup the surfaced FunctionCall
// has no result to pair with and the next turn would loop with empty data.
func TestConvertResponse_WebSearchToolResult_RoutesToReceiver(t *testing.T) {
	body := `{
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-test",
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 1, "output_tokens": 2},
		"content": [
			{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}},
			{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
				{"type": "web_search_result", "url": "https://example.com", "title": "Example", "page_age": "1d", "encrypted_content": "ENC"}
			]}
		]
	}`
	msg := unmarshalMessage(t, body)

	receiver := &fakeServerToolWithReceiver{
		fakeServerTool: fakeServerTool{param: anthropic.ToolUnionParam{
			OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{},
		}},
	}
	req := &model.LLMRequest{Tools: map[string]any{"web_search": receiver}}

	m := &Model{modelName: "test-model"}
	if _, err := m.convertResponse(req, msg); err != nil {
		t.Fatalf("convertResponse returned error: %v", err)
	}

	stored, ok := receiver.stored["srvtoolu_1"]
	if !ok {
		t.Fatalf("receiver did not record result for srvtoolu_1, stored=%v", receiver.stored)
	}
	rawResults, ok := stored["results"].([]map[string]any)
	if !ok {
		t.Fatalf("stored[results] is %T, want []map[string]any", stored["results"])
	}
	if len(rawResults) != 1 {
		t.Fatalf("len(results) = %d, want 1", len(rawResults))
	}
	if got := rawResults[0]["url"]; got != "https://example.com" {
		t.Errorf("results[0].url = %v, want example.com", got)
	}
	if got := rawResults[0]["encrypted_content"]; got != "ENC" {
		t.Errorf("results[0].encrypted_content = %v, want ENC", got)
	}
	// No client-side tool_use in this response, so the receiver must be told
	// it's safe to skip the follow-up LLM turn — Anthropic already returned
	// the model's final text inline.
	if !receiver.skipFollowups["srvtoolu_1"] {
		t.Errorf("expected skipFollowupTurn=true for a lone server-tool turn")
	}
}

// When the response mixes a server tool with a client-side tool_use, the
// receiver must be told NOT to skip the follow-up turn — the model still
// needs to see the client tool's result on the next call. Skipping here
// would silently lose summarization of that other tool's output.
func TestConvertResponse_WebSearchToolResult_MixedTurn(t *testing.T) {
	body := `{
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-test",
		"stop_reason": "tool_use",
		"usage": {"input_tokens": 1, "output_tokens": 2},
		"content": [
			{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}},
			{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
				{"type": "web_search_result", "url": "https://example.com", "title": "Example", "page_age": "1d", "encrypted_content": "ENC"}
			]},
			{"type": "tool_use", "id": "toolu_1", "name": "my_func", "input": {}}
		]
	}`
	msg := unmarshalMessage(t, body)

	receiver := &fakeServerToolWithReceiver{
		fakeServerTool: fakeServerTool{param: anthropic.ToolUnionParam{
			OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{},
		}},
	}
	req := &model.LLMRequest{Tools: map[string]any{"web_search": receiver}}

	m := &Model{modelName: "test-model"}
	if _, err := m.convertResponse(req, msg); err != nil {
		t.Fatalf("convertResponse returned error: %v", err)
	}

	if receiver.skipFollowups["srvtoolu_1"] {
		t.Errorf("expected skipFollowupTurn=false for a mixed turn so the loop continues")
	}
}

// Errors from web_search must be surfaced to the receiver as well, otherwise
// Run would return a generic "no result" error that obscures what actually
// happened (e.g. max_uses_exceeded). Preserving the error code lets the agent
// react meaningfully.
func TestConvertResponse_WebSearchToolResult_Error(t *testing.T) {
	body := `{
		"id": "msg_1",
		"type": "message",
		"role": "assistant",
		"model": "claude-test",
		"stop_reason": "end_turn",
		"usage": {"input_tokens": 1, "output_tokens": 2},
		"content": [
			{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "x"}},
			{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}}
		]
	}`
	msg := unmarshalMessage(t, body)

	receiver := &fakeServerToolWithReceiver{
		fakeServerTool: fakeServerTool{param: anthropic.ToolUnionParam{
			OfWebSearchTool20250305: &anthropic.WebSearchTool20250305Param{},
		}},
	}
	req := &model.LLMRequest{Tools: map[string]any{"web_search": receiver}}

	m := &Model{modelName: "test-model"}
	if _, err := m.convertResponse(req, msg); err != nil {
		t.Fatalf("convertResponse returned error: %v", err)
	}

	stored := receiver.stored["srvtoolu_1"]
	if stored == nil {
		t.Fatalf("error result was not stored, stored=%v", receiver.stored)
	}
	if got := stored["error"]; got != "max_uses_exceeded" {
		t.Errorf("stored[error] = %v, want max_uses_exceeded", got)
	}
}

// When the conversation history already contains FunctionCall/FunctionResponse
// parts naming a server-side tool (because we surfaced them in a prior turn),
// they must NOT be marshaled as plain tool_use / tool_result blocks on the way
// back out — Anthropic would reject the request because those names map to
// server tools and require web_search_tool_result blocks instead. Filtering
// keeps follow-up turns working without a stateful round-trip table.
func TestConvertContentToMessage_FiltersServerToolBlocks(t *testing.T) {
	m := &Model{modelName: "test-model"}
	serverNames := map[string]struct{}{"web_search": {}}

	t.Run("FunctionCall for server tool is dropped", func(t *testing.T) {
		content := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				{Text: "Looking up Seattle weather."},
				{FunctionCall: &genai.FunctionCall{ID: "srvtoolu_1", Name: "web_search", Args: map[string]any{"query": "x"}}},
			},
		}
		msg, err := m.convertContentToMessage(content, serverNames)
		if err != nil {
			t.Fatalf("convertContentToMessage error: %v", err)
		}
		if msg == nil {
			t.Fatalf("message unexpectedly nil")
		}
		for _, b := range msg.Content {
			if b.OfToolUse != nil {
				t.Errorf("tool_use block leaked into outgoing message: %+v", b.OfToolUse)
			}
		}
	})

	t.Run("FunctionResponse for server tool is dropped, leaving an empty user msg as nil", func(t *testing.T) {
		content := &genai.Content{
			Role: "user",
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: "srvtoolu_1", Name: "web_search", Response: map[string]any{"results": []any{}}}},
			},
		}
		msg, err := m.convertContentToMessage(content, serverNames)
		if err != nil {
			t.Fatalf("convertContentToMessage error: %v", err)
		}
		if msg != nil {
			t.Errorf("expected nil message, got %+v", msg)
		}
	})

	t.Run("non-server tool calls/responses are preserved", func(t *testing.T) {
		content := &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "toolu_1", Name: "my_tool", Args: map[string]any{}}},
			},
		}
		msg, err := m.convertContentToMessage(content, serverNames)
		if err != nil {
			t.Fatalf("convertContentToMessage error: %v", err)
		}
		if msg == nil || len(msg.Content) != 1 || msg.Content[0].OfToolUse == nil {
			t.Fatalf("expected one tool_use block, got %+v", msg)
		}
	})
}

// collectServerToolNames is the seam buildMessageParams uses to find which
// tool names should be filtered out of outgoing messages. Verifying it here
// keeps the expectation localized: anything implementing the contributor
// interface counts, anything else is ignored.
func TestCollectServerToolNames(t *testing.T) {
	tools := map[string]any{
		"web_search":  fakeServerTool{},
		"my_function": struct{}{},
	}
	got := collectServerToolNames(tools)
	want := map[string]struct{}{"web_search": {}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("collectServerToolNames = %v, want %v", got, want)
	}
}
