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
	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/adk/model"
	"google.golang.org/adk/tool"
)

// WebSearch enables Anthropic's native web_search tool. Anthropic executes the
// search server-side and returns the results inline with the response, so this
// tool deliberately does not register a FunctionDeclaration and its Run method
// is never invoked.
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
}

// NewWebSearch returns a zero-config WebSearch ready to register on an agent.
func NewWebSearch() tool.Tool { return WebSearch{} }

func (WebSearch) Name() string        { return "web_search" }
func (WebSearch) Description() string { return "Search the live web for up-to-date information." }
func (WebSearch) IsLongRunning() bool { return false }

// ProcessRequest inserts this tool into req.Tools so the Anthropic adapter can
// discover it. We intentionally skip toolutils.PackTool — server-side tools
// must not appear as FunctionDeclarations, or the model would see the tool
// twice (once natively, once as a function) and the adapter would have to
// reconcile a tool_use block it cannot actually execute.
func (w WebSearch) ProcessRequest(_ tool.Context, req *model.LLMRequest) error {
	if req.Tools == nil {
		req.Tools = make(map[string]any)
	}
	req.Tools[w.Name()] = w
	return nil
}

// AnthropicToolParam satisfies anthropic.AnthropicServerToolContributor.
func (w WebSearch) AnthropicToolParam() anthropic.ToolUnionParam {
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
