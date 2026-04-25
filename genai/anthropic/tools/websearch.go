// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

// Package tools provides ADK tools that enable Anthropic's server-side tools
// (e.g. web_search). These tools plug into an ADK agent the same way any
// other tool does; the Anthropic adapter discovers them via the
// AnthropicServerToolContributor interface and injects the corresponding
// native tool definition into the outgoing API request.
package tools

import (
	"fmt"
	"sync"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/adk/model"
	"google.golang.org/adk/tool"
	"google.golang.org/genai"
)

// WebSearch enables Anthropic's native web_search tool. Anthropic executes the
// search server-side and returns the results inline with the response. The
// adapter forwards those inline results into the per-instance results buffer
// (via StoreServerToolResult) so Run can echo them back to the ADK as a
// FunctionResponse, giving the conversation trace a proper call/response
// pair rather than a free-standing tool_use entry.
type WebSearch struct {
	// MaxUses caps the number of searches per request. Zero means "SDK default".
	MaxUses int
	// AllowedDomains restricts results to these domains. Mutually exclusive with
	// BlockedDomains per the Anthropic API.
	AllowedDomains []string
	// BlockedDomains removes these domains from results.
	BlockedDomains []string
	// UserLocation is forwarded verbatim when non-nil to bias results by locale.
	UserLocation *anthropic.WebSearchTool20250305UserLocationParam

	// results buffers per-call search results keyed by Anthropic tool_use ID.
	// Allocated lazily by ensureResults so tests and ProcessRequest can both
	// rely on it being non-nil before the adapter writes into it.
	results *sync.Map
}

// NewWebSearch returns a zero-config WebSearch ready to register on an agent.
func NewWebSearch() tool.Tool { return &WebSearch{} }

func (*WebSearch) Name() string        { return "web_search" }
func (*WebSearch) Description() string { return "Search the live web for up-to-date information." }
func (*WebSearch) IsLongRunning() bool { return false }

// ProcessRequest inserts a per-request *WebSearch into req.Tools so the
// Anthropic adapter can discover it (via AnthropicServerToolContributor) and
// later route inline search results back into the same instance (via
// AnthropicServerToolResultReceiver). The user's WebSearch value stays
// untouched; we copy its config into a fresh pointer-typed instance so the
// results buffer doesn't leak across requests.
//
// We intentionally skip toolutils.PackTool — server-side tools must not appear
// as FunctionDeclarations on the outgoing API request, or the model would see
// the tool twice (once natively, once as a function).
func (w WebSearch) ProcessRequest(_ tool.Context, req *model.LLMRequest) error {
	if req.Tools == nil {
		req.Tools = make(map[string]any)
	}
	inst := &WebSearch{
		MaxUses:        w.MaxUses,
		AllowedDomains: w.AllowedDomains,
		BlockedDomains: w.BlockedDomains,
		UserLocation:   w.UserLocation,
	}
	inst.ensureResults()
	req.Tools[inst.Name()] = inst
	return nil
}

// AnthropicToolParam satisfies anthropic.AnthropicServerToolContributor.
func (w *WebSearch) AnthropicToolParam() anthropic.ToolUnionParam {
	p := &anthropic.WebSearchTool20250305Param{}
	if w.MaxUses > 0 {
		p.MaxUses = anthropic.Int(int64(w.MaxUses))
	}
	if len(w.AllowedDomains) > 0 {
		p.AllowedDomains = w.AllowedDomains
	}
	if len(w.BlockedDomains) > 0 {
		p.BlockedDomains = w.BlockedDomains
	}
	if w.UserLocation != nil {
		p.UserLocation = *w.UserLocation
	}
	return anthropic.ToolUnionParam{OfWebSearchTool20250305: p}
}

// Declaration produces the ADK metadata that lets the runtime type-assert
// *WebSearch to its FunctionTool interface and dispatch Run. The schema is
// permissive because the model never actually emits a FunctionCall against
// this declaration — it calls Anthropic's native web_search instead, and we
// surface that call as a FunctionCall after the fact in the adapter.
func (w *WebSearch) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:        w.Name(),
		Description: w.Description(),
		ParametersJsonSchema: map[string]any{
			"type":                 "object",
			"properties":           map[string]any{},
			"additionalProperties": true,
		},
	}
}

// bufferedResult holds one inline server-tool payload alongside the hint the
// adapter passed in: if skipFollowup is true, Run will set SkipSummarization
// on its FunctionResponse event so the outer loop terminates without a second
// LLM round. We keep the hint per-ID rather than per-tool because a single
// WebSearch instance can buffer results for multiple server_tool_use blocks
// in a single response, and only some of them might justify skipping.
type bufferedResult struct {
	result       map[string]any
	skipFollowup bool
}

// StoreServerToolResult buffers an inline web_search_tool_result for Run to
// pick up later. Implements anthropic.AnthropicServerToolResultReceiver.
func (w *WebSearch) StoreServerToolResult(toolUseID string, result map[string]any, skipFollowupTurn bool) {
	w.ensureResults()
	w.results.Store(toolUseID, bufferedResult{result: result, skipFollowup: skipFollowupTurn})
}

// Run echoes the buffered result for the tool_use ID the ADK is dispatching.
// When the originating Anthropic response had no other (client-side) tool_use
// blocks, the adapter signaled skipFollowupTurn=true and we terminate the
// outer agent loop — Anthropic already inlined the model's final text in the
// same response, and a second LLM call would be both redundant and unsafe to
// send (the filtered conversation would end in an assistant message). When
// the response was a mixed turn, we let the loop continue so the model can
// see the other tools' results.
func (w *WebSearch) Run(ctx tool.Context, _ any) (map[string]any, error) {
	id := ctx.FunctionCallID()
	w.ensureResults()
	if v, ok := w.results.LoadAndDelete(id); ok {
		buf := v.(bufferedResult)
		if buf.skipFollowup {
			ctx.Actions().SkipSummarization = true
		}
		return buf.result, nil
	}
	return map[string]any{
		"error": fmt.Sprintf("no buffered web_search result for tool_use_id %q", id),
	}, nil
}

// ensureResults lazily allocates the results buffer. Both ProcessRequest (the
// normal path) and tests need this; centralizing the nil check keeps the rest
// of the file simple.
func (w *WebSearch) ensureResults() {
	if w.results == nil {
		w.results = &sync.Map{}
	}
}
