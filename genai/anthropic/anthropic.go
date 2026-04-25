// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package anthropic

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"regexp"
	"sort"
	"strings"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

// AnthropicServerToolContributor is implemented by ADK tools that want to
// inject an Anthropic server-side tool (web_search, bash, text_editor, ...)
// into the outgoing API request. The adapter discovers contributors by
// iterating LLMRequest.Tools and type-asserting each value; contributors
// bypass the FunctionDeclaration path because Anthropic executes these tools
// server-side and returns their results inline.
type AnthropicServerToolContributor interface {
	AnthropicToolParam() anthropic.ToolUnionParam
}

// AnthropicServerToolResultReceiver is implemented by server-tool contributors
// that want to receive the inline result Anthropic returns for one of their
// tool_use blocks. The adapter calls StoreServerToolResult once per
// web_search_tool_result (and equivalents) it sees in the response, keyed by
// the originating tool_use ID. The contributor's Run method later reads from
// that buffer to surface the result to the ADK as a FunctionResponse, so that
// the FunctionCall the adapter emitted for the matching server_tool_use block
// has a matching FunctionResponse event in the conversation trace.
//
// skipFollowupTurn is true when the originating response contained no regular
// (client-side) tool_use blocks — meaning the model already produced its
// synthesis text inline and a follow-up LLM call would be both redundant and
// unsafe to send (after filtering, the request would end in an assistant
// message, which Anthropic rejects). When true, Run should set
// ctx.Actions().SkipSummarization on its FunctionResponse event so the outer
// agent loop terminates. When false (mixed turn), Run must not skip the
// follow-up — Anthropic still needs to see the other tools' results.
type AnthropicServerToolResultReceiver interface {
	StoreServerToolResult(toolUseID string, result map[string]any, skipFollowupTurn bool)
}

var _ model.LLM = &Model{}

var (
	ErrNoContentInResponse = errors.New("no content in Anthropic response")
)

// anthropicToolIDPattern matches valid Anthropic tool_use IDs: ^[a-zA-Z0-9_-]+$
var anthropicToolIDPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)

// Model implements model.LLM using the official Anthropic Go SDK.
type Model struct {
	client               *anthropic.Client
	modelName            string
	maxOutputTokens      int
	thinkingBudgetTokens int
}

// HTTPOptions holds optional HTTP-level configuration for the Anthropic client.
type HTTPOptions struct {
	Headers http.Header
}

// Config holds configuration for creating a new Model.
type Config struct {
	// APIKey is the Anthropic API key. If empty, uses ANTHROPIC_API_KEY env var.
	APIKey string
	// BaseURL is the API base URL (optional, for custom endpoints).
	BaseURL string
	// ModelName is the model to use (e.g., "claude-sonnet-4-5-20250929").
	ModelName string
	// MaxOutputTokens sets the default maximum number of tokens Claude can generate in its response.
	// This is an output-only limit and does not affect the input/context window.
	// If zero, defaults to 4096.
	MaxOutputTokens int
	// ThinkingBudgetTokens enables extended thinking and sets how many output tokens Claude
	// can spend generating its internal reasoning before producing the final response.
	// Thinking tokens are output tokens — Claude generates the reasoning as text, it just
	// isn't shown to the user (or is returned in a separate block).
	// Must be >= 1024 and strictly less than MaxOutputTokens.
	// If zero, extended thinking is disabled.
	ThinkingBudgetTokens int
	// HTTPOptions holds optional HTTP-level overrides (e.g. extra headers).
	HTTPOptions HTTPOptions
}

// New creates an Anthropic client from config (API key, base URL, model name).
func New(cfg Config) *Model {
	opts := []option.RequestOption{}

	if cfg.APIKey != "" {
		opts = append(opts, option.WithAPIKey(cfg.APIKey))
	}
	if cfg.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(cfg.BaseURL))
	}
	for k, vals := range cfg.HTTPOptions.Headers {
		for _, v := range vals {
			opts = append(opts, option.WithHeaderAdd(k, v))
		}
	}

	client := anthropic.NewClient(opts...)

	return &Model{
		client:               &client,
		modelName:            cfg.ModelName,
		maxOutputTokens:      cfg.MaxOutputTokens,
		thinkingBudgetTokens: cfg.ThinkingBudgetTokens,
	}
}

// Name returns the model name (e.g. "claude-sonnet-4-5-20250929").
func (m *Model) Name() string {
	return m.modelName
}

// GenerateContent sends the request to Anthropic and returns responses (streaming or single).
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}
	return m.generate(ctx, req)
}

// generate sends a single request and yields one complete response.
func (m *Model) generate(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildMessageParams(req)
		if err != nil {
			yield(nil, err)
			return
		}

		resp, err := m.client.Messages.New(ctx, params)
		if err != nil {
			yield(nil, err)
			return
		}

		llmResp, err := m.convertResponse(req, resp)
		if err != nil {
			yield(nil, err)
			return
		}

		yield(llmResp, nil)
	}
}

// generateStream sends a request and yields partial responses as they arrive, then a final complete one.
func (m *Model) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildMessageParams(req)
		if err != nil {
			yield(nil, err)
			return
		}

		stream := m.client.Messages.NewStreaming(ctx, params)

		message := anthropic.Message{}

		for stream.Next() {
			event := stream.Current()
			if err := message.Accumulate(event); err != nil {
				yield(nil, err)
				return
			}

			// Yield partial text content
			switch eventVariant := event.AsAny().(type) {
			case anthropic.ContentBlockDeltaEvent:
				switch deltaVariant := eventVariant.Delta.AsAny().(type) {
				case anthropic.TextDelta:
					if deltaVariant.Text != "" {
						part := &genai.Part{Text: deltaVariant.Text}
						llmResp := &model.LLMResponse{
							Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}},
							Partial:      true,
							TurnComplete: false,
						}
						if !yield(llmResp, nil) {
							return
						}
					}
				}
			}
		}

		if err := stream.Err(); err != nil {
			yield(nil, err)
			return
		}

		// Build final aggregated response
		llmResp, err := m.convertResponse(req, &message)
		if err != nil {
			yield(nil, err)
			return
		}

		llmResp.Partial = false
		llmResp.TurnComplete = true
		yield(llmResp, nil)
	}
}

// buildMessageParams converts an LLMRequest into Anthropic's API format (system prompt, messages, tools, config).
func (m *Model) buildMessageParams(req *model.LLMRequest) (anthropic.MessageNewParams, error) {
	// Default max tokens (required by Anthropic API)
	maxTokens := int64(4096)
	if m.maxOutputTokens > 0 {
		maxTokens = int64(m.maxOutputTokens)
	}
	if req.Config != nil && req.Config.MaxOutputTokens > 0 {
		maxTokens = int64(req.Config.MaxOutputTokens)
	}

	params := anthropic.MessageNewParams{
		Model:     anthropic.Model(m.modelName),
		MaxTokens: maxTokens,
	}

	if m.thinkingBudgetTokens > 0 {
		params.Thinking = anthropic.ThinkingConfigParamUnion{
			OfEnabled: &anthropic.ThinkingConfigEnabledParam{
				BudgetTokens: int64(m.thinkingBudgetTokens),
			},
		}
	}

	// Add system instruction if present
	if req.Config != nil && req.Config.SystemInstruction != nil {
		systemText := extractTextFromContent(req.Config.SystemInstruction)
		if systemText != "" {
			params.System = []anthropic.TextBlockParam{
				{Text: systemText},
			}
		}
	}

	// Server-side tools (web_search, ...) surface to the ADK as
	// FunctionCall/FunctionResponse parts, so on follow-up turns those parts
	// are replayed in req.Contents. They must be filtered out of the outgoing
	// Anthropic message — those names map to native server tools, not the
	// generic tool_use/tool_result blocks we'd otherwise emit, and Anthropic
	// rejects the request if it sees a tool_use block referencing a name that
	// isn't declared as a function tool.
	serverNames := collectServerToolNames(req.Tools)

	// Convert content messages
	messages := []anthropic.MessageParam{}
	for _, content := range req.Contents {
		msg, err := m.convertContentToMessage(content, serverNames)
		if err != nil {
			return anthropic.MessageNewParams{}, err
		}
		if msg != nil {
			messages = append(messages, *msg)
		}
	}

	// Repair message history to comply with Anthropic's requirements
	// (each tool_use must have a corresponding tool_result immediately after)
	messages = repairMessageHistory(messages)

	params.Messages = messages

	// Apply config settings
	if req.Config != nil {
		if req.Config.Temperature != nil {
			params.Temperature = anthropic.Float(float64(*req.Config.Temperature))
		}
		if req.Config.TopP != nil {
			params.TopP = anthropic.Float(float64(*req.Config.TopP))
		}
		if len(req.Config.StopSequences) > 0 {
			params.StopSequences = req.Config.StopSequences
		}

		// Convert tools
		tools, err := m.convertTools(req.Config.Tools)
		if err != nil {
			return anthropic.MessageNewParams{}, err
		}
		tools = append(tools, collectServerToolContributors(req.Tools)...)
		if len(tools) > 0 {
			params.Tools = tools
		}

		// ToolConfig → tool_choice
		//
		// Maps genai.FunctionCallingConfig.Mode to Anthropic's tool_choice:
		//   ModeAuto → {type: "auto"} (default behaviour; model may or may not call a tool)
		//   ModeAny  → {type: "any"}  (model MUST call a tool; use for agentic loops
		//                              that can't handle a plain-text reply)
		//   ModeNone → {type: "none"} (tools disabled for this call even if provided)
		//
		// When AllowedFunctionNames holds exactly one name with ModeAny, Anthropic's
		// equivalent is {type: "tool", name: "..."}. For multiple names we fall back
		// to {type: "any"} because Anthropic's tool variant accepts a single name,
		// not a list — same pragmatic choice as the OpenAI adapter. Callers who need
		// a multi-function allowlist should rely on ModeAny plus prompt-level
		// instructions to pick within the allowed set.
		if req.Config.ToolConfig != nil && req.Config.ToolConfig.FunctionCallingConfig != nil {
			fcc := req.Config.ToolConfig.FunctionCallingConfig
			switch fcc.Mode {
			case genai.FunctionCallingConfigModeAuto:
				params.ToolChoice = anthropic.ToolChoiceUnionParam{
					OfAuto: &anthropic.ToolChoiceAutoParam{},
				}
			case genai.FunctionCallingConfigModeNone:
				params.ToolChoice = anthropic.ToolChoiceUnionParam{
					OfNone: &anthropic.ToolChoiceNoneParam{},
				}
			case genai.FunctionCallingConfigModeAny:
				if len(fcc.AllowedFunctionNames) == 1 {
					params.ToolChoice = anthropic.ToolChoiceParamOfTool(fcc.AllowedFunctionNames[0])
				} else {
					params.ToolChoice = anthropic.ToolChoiceUnionParam{
						OfAny: &anthropic.ToolChoiceAnyParam{},
					}
				}
			}
		}
	}

	return params, nil
}

// convertContentToMessage transforms a genai.Content (text, images, tool calls/results) into an Anthropic message.
//
// FunctionCall/FunctionResponse parts whose Name is in serverToolNames are
// dropped: those refer to Anthropic server-side tools (web_search, ...) that
// cannot legally appear as plain tool_use/tool_result blocks in an outgoing
// request. Anthropic re-runs the search server-side on the next turn if it
// needs it; the model retains the synthesis text from the prior turn.
func (m *Model) convertContentToMessage(content *genai.Content, serverToolNames map[string]struct{}) (*anthropic.MessageParam, error) {
	role := convertRoleToAnthropic(content.Role)

	var blocks []anthropic.ContentBlockParamUnion

	for _, part := range content.Parts {
		if part.Text != "" {
			blocks = append(blocks, anthropic.NewTextBlock(part.Text))
		}

		if part.InlineData != nil {
			block, err := convertInlineDataToBlock(part.InlineData)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, *block)
		}

		if part.FunctionCall != nil {
			if _, isServer := serverToolNames[part.FunctionCall.Name]; isServer {
				continue
			}
			blocks = append(blocks, anthropic.ContentBlockParamUnion{
				OfToolUse: &anthropic.ToolUseBlockParam{
					ID:    sanitizeToolID(part.FunctionCall.ID),
					Name:  part.FunctionCall.Name,
					Input: convertToolInputToRaw(part.FunctionCall.Args),
				},
			})
		}

		if part.FunctionResponse != nil {
			if _, isServer := serverToolNames[part.FunctionResponse.Name]; isServer {
				continue
			}
			responseJSON, err := json.Marshal(part.FunctionResponse.Response)
			if err != nil {
				return nil, fmt.Errorf("failed to marshal function response: %w", err)
			}
			blocks = append(blocks, anthropic.NewToolResultBlock(sanitizeToolID(part.FunctionResponse.ID), string(responseJSON), false))
		}
	}

	if len(blocks) == 0 {
		return nil, nil
	}

	return &anthropic.MessageParam{Role: role, Content: blocks}, nil
}

// convertResponse transforms Anthropic's response (text, tool_use blocks, usage) into the generic LLMResponse.
//
// Server-side tools (web_search, ...) get special handling. server_tool_use
// blocks surface as FunctionCall parts so the ADK dispatches them through its
// normal tool-call flow, and the matching web_search_tool_result blocks are
// routed back into the originating tool's results buffer (via
// AnthropicServerToolResultReceiver) so its Run method can echo them as the
// paired FunctionResponse. Without that round-trip, conversations that use a
// server-side tool show up in traces with no call/response pair.
func (m *Model) convertResponse(req *model.LLMRequest, resp *anthropic.Message) (*model.LLMResponse, error) {
	content := &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{},
	}

	// Track which name produced each server_tool_use ID so we can route the
	// matching web_search_tool_result block to the right receiver. Anthropic
	// guarantees the use block precedes its result block in the same response.
	serverToolNamesByID := map[string]string{}

	// Detect whether this response also contains a client-side tool_use. The
	// receiver uses this to decide whether Run should skip the follow-up LLM
	// turn: a "lone" server-tool turn is safe to terminate (Anthropic already
	// produced final text inline), but a mixed turn must continue so the model
	// can see the other tool's result.
	hasClientToolUse := false
	for _, block := range resp.Content {
		if _, ok := block.AsAny().(anthropic.ToolUseBlock); ok {
			hasClientToolUse = true
			break
		}
	}

	// Convert content blocks
	for _, block := range resp.Content {
		switch variant := block.AsAny().(type) {
		case anthropic.TextBlock:
			content.Parts = append(content.Parts, &genai.Part{Text: variant.Text})
		case anthropic.ToolUseBlock:
			content.Parts = append(content.Parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   variant.ID,
					Name: variant.Name,
					Args: convertToolInput(variant.Input),
				},
			})
		case anthropic.ServerToolUseBlock:
			serverToolNamesByID[variant.ID] = string(variant.Name)
			content.Parts = append(content.Parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   variant.ID,
					Name: string(variant.Name),
					Args: convertToolInput(variant.Input),
				},
			})
		case anthropic.WebSearchToolResultBlock:
			toolName := serverToolNamesByID[variant.ToolUseID]
			if toolName == "" {
				// Result without a matching server_tool_use block — should not
				// happen, but be defensive: fall back to the SDK's name constant
				// for web_search, the only server-tool currently known.
				toolName = "web_search"
			}
			result := convertWebSearchToolResult(variant)
			storeServerToolResult(req, toolName, variant.ToolUseID, result, !hasClientToolUse)
		}
	}

	// Convert usage metadata
	var usageMetadata *genai.GenerateContentResponseUsageMetadata
	if resp.Usage.InputTokens > 0 || resp.Usage.OutputTokens > 0 {
		usageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     int32(resp.Usage.InputTokens),
			CandidatesTokenCount: int32(resp.Usage.OutputTokens),
			TotalTokenCount:      int32(resp.Usage.InputTokens + resp.Usage.OutputTokens),
		}
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: usageMetadata,
		FinishReason:  convertStopReason(resp.StopReason),
		TurnComplete:  true,
	}, nil
}

// collectServerToolNames returns the names of entries in req.Tools that
// implement AnthropicServerToolContributor. Used to filter outgoing messages
// (so server-tool FunctionCall/Response parts replayed from history don't
// leak as plain tool_use/tool_result blocks) and to short-circuit lookups
// when stashing inline server-tool results.
func collectServerToolNames(tools map[string]any) map[string]struct{} {
	if len(tools) == 0 {
		return nil
	}
	out := make(map[string]struct{})
	for name, t := range tools {
		if _, ok := t.(AnthropicServerToolContributor); ok {
			out[name] = struct{}{}
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// storeServerToolResult routes one inline server-tool result back to the
// originating tool's receiver, keyed by the Anthropic tool_use ID. The tool
// instance must implement AnthropicServerToolResultReceiver — currently the
// WebSearch tool is the only one. Silent no-op when the tool isn't registered
// or doesn't implement the receiver: the FunctionCall has already been
// surfaced, and Run will report a structured "no result" if the buffer is
// empty.
func storeServerToolResult(req *model.LLMRequest, toolName, toolUseID string, result map[string]any, skipFollowupTurn bool) {
	if req == nil || req.Tools == nil {
		return
	}
	t, ok := req.Tools[toolName]
	if !ok {
		return
	}
	if r, ok := t.(AnthropicServerToolResultReceiver); ok {
		r.StoreServerToolResult(toolUseID, result, skipFollowupTurn)
	}
}

// convertWebSearchToolResult flattens a web_search_tool_result block into a
// FunctionResponse-friendly map. The shape mirrors what Anthropic returns: on
// success, "results" holds an array of {url,title,page_age,encrypted_content}
// maps; on failure, "error" carries the API's error_code so the agent can
// tell why the search didn't run.
func convertWebSearchToolResult(block anthropic.WebSearchToolResultBlock) map[string]any {
	if results := block.Content.AsWebSearchResultBlockArray(); len(results) > 0 {
		entries := make([]map[string]any, 0, len(results))
		for _, r := range results {
			entries = append(entries, map[string]any{
				"url":               r.URL,
				"title":             r.Title,
				"page_age":          r.PageAge,
				"encrypted_content": r.EncryptedContent,
			})
		}
		return map[string]any{"results": entries}
	}
	errBlock := block.Content.AsResponseWebSearchToolResultError()
	return map[string]any{"error": string(errBlock.ErrorCode)}
}

// collectServerToolContributors walks req.Tools (the map of ADK tool instances
// attached to the request) and pulls out anything that implements
// AnthropicServerToolContributor. Keys are sorted so the resulting slice is
// deterministic — Go map iteration is randomised, and unordered params make
// for flaky tests and unnecessary cache misses.
func collectServerToolContributors(tools map[string]any) []anthropic.ToolUnionParam {
	if len(tools) == 0 {
		return nil
	}
	names := make([]string, 0, len(tools))
	for name, t := range tools {
		if _, ok := t.(AnthropicServerToolContributor); ok {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return nil
	}
	sort.Strings(names)
	out := make([]anthropic.ToolUnionParam, 0, len(names))
	for _, name := range names {
		out = append(out, tools[name].(AnthropicServerToolContributor).AnthropicToolParam())
	}
	return out
}

// convertTools transforms genai tool definitions into Anthropic's tool format (name, description, JSON schema).
func (m *Model) convertTools(genaiTools []*genai.Tool) ([]anthropic.ToolUnionParam, error) {
	var tools []anthropic.ToolUnionParam

	for _, genaiTool := range genaiTools {
		if genaiTool == nil {
			continue
		}

		for _, funcDecl := range genaiTool.FunctionDeclarations {
			params := funcDecl.ParametersJsonSchema
			if params == nil {
				params = funcDecl.Parameters
			}

			var inputSchema anthropic.ToolInputSchemaParam
			// Type is required by Anthropic API, must be "object"
			inputSchema.Type = "object"
			if params != nil {
				// ParametersJsonSchema is typically *jsonschema.Schema, not map[string]any.
				// Marshal/unmarshal normalises any concrete type into a plain map so we
				// can extract fields generically. If it is already a map (e.g. built by
				// hand in Go) we use it directly to avoid the round-trip.
				var m map[string]any
				if dm, ok := params.(map[string]any); ok {
					m = dm
				} else {
					jsonBytes, err := json.Marshal(params)
					if err == nil {
						json.Unmarshal(jsonBytes, &m) //nolint:errcheck
					}
				}
				if m != nil {
					if props, ok := m["properties"]; ok {
						inputSchema.Properties = props
					}
					// After json.Unmarshal, string arrays always arrive as []interface{},
					// never []string, regardless of the source type. We handle both to be
					// defensive: []string covers maps built directly in Go without a JSON
					// round-trip; []interface{} covers the normal unmarshal path.
					switch req := m["required"].(type) {
					case []string:
						inputSchema.Required = req
					case []interface{}:
						strs := make([]string, len(req))
						for i, v := range req {
							strs[i] = fmt.Sprint(v)
						}
						inputSchema.Required = strs
					}
				}
			}

			tools = append(tools, anthropic.ToolUnionParam{
				OfTool: &anthropic.ToolParam{
					Name:        funcDecl.Name,
					Description: anthropic.String(funcDecl.Description),
					InputSchema: inputSchema,
				},
			})
		}
	}

	return tools, nil
}

// convertRoleToAnthropic maps "user"/"model" to Anthropic's role enum (user/assistant).
func convertRoleToAnthropic(role string) anthropic.MessageParamRole {
	switch role {
	case "user":
		return anthropic.MessageParamRoleUser
	case "model":
		return anthropic.MessageParamRoleAssistant
	default:
		return anthropic.MessageParamRoleUser
	}
}

// convertStopReason maps Anthropic's stop reasons (end_turn, max_tokens, tool_use) to genai.FinishReason.
func convertStopReason(reason anthropic.StopReason) genai.FinishReason {
	switch reason {
	case anthropic.StopReasonEndTurn:
		return genai.FinishReasonStop
	case anthropic.StopReasonMaxTokens:
		return genai.FinishReasonMaxTokens
	case anthropic.StopReasonStopSequence:
		return genai.FinishReasonStop
	case anthropic.StopReasonToolUse:
		return genai.FinishReasonStop
	default:
		return genai.FinishReasonUnspecified
	}
}

// emptyJSONObject is the JSON representation of an empty object.
var emptyJSONObject = json.RawMessage(`{}`)

// convertToolInputToRaw converts tool input to json.RawMessage for sending to Anthropic API.
// Handles nil values and nil maps inside interfaces by returning "{}".
func convertToolInputToRaw(input any) json.RawMessage {
	if input == nil {
		return emptyJSONObject
	}

	// If already json.RawMessage, use directly
	if raw, ok := input.(json.RawMessage); ok && len(raw) > 0 {
		return raw
	}

	// Marshal to JSON (handles nil maps inside interface correctly)
	data, err := json.Marshal(input)
	if err != nil || len(data) == 0 || string(data) == "null" {
		return emptyJSONObject
	}
	return data
}

// convertToolInput converts tool input to map[string]any for storing in genai.FunctionCall.Args.
// Used when receiving tool_use blocks from Anthropic responses.
func convertToolInput(input any) map[string]any {
	if input == nil {
		return map[string]any{}
	}
	if m, ok := input.(map[string]any); ok {
		return m
	}

	// Get JSON bytes: use directly if json.RawMessage, otherwise marshal
	var data []byte
	if raw, ok := input.(json.RawMessage); ok {
		data = raw
	} else {
		var err error
		if data, err = json.Marshal(input); err != nil {
			return map[string]any{}
		}
	}

	var result map[string]any
	if err := json.Unmarshal(data, &result); err != nil {
		return map[string]any{}
	}
	return result
}

// extractTextFromContent concatenates all text parts from a genai.Content with newlines.
func extractTextFromContent(content *genai.Content) string {
	if content == nil {
		return ""
	}
	var texts []string
	for _, part := range content.Parts {
		if part.Text != "" {
			texts = append(texts, part.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// sanitizeToolID replaces invalid tool IDs (chars outside [a-zA-Z0-9_-]) with a SHA256-based valid ID.
func sanitizeToolID(id string) string {
	if anthropicToolIDPattern.MatchString(id) {
		return id
	}

	// Generate a valid ID from the original using SHA256
	hash := sha256.Sum256([]byte(id))
	return "toolu_" + hex.EncodeToString(hash[:16])
}

// repairMessageHistory removes orphaned tool_use blocks (those without a matching tool_result in the next message).
func repairMessageHistory(messages []anthropic.MessageParam) []anthropic.MessageParam {
	if len(messages) == 0 {
		return messages
	}

	result := make([]anthropic.MessageParam, 0, len(messages))

	for i := 0; i < len(messages); i++ {
		msg := messages[i]

		// Check if this assistant message has tool_use blocks
		if msg.Role == anthropic.MessageParamRoleAssistant {
			toolUseIDs := extractToolUseIDs(msg)

			if len(toolUseIDs) > 0 {
				// Check if next message is a user message with matching tool_results
				if i+1 < len(messages) && messages[i+1].Role == anthropic.MessageParamRoleUser {
					toolResultIDs := extractToolResultIDs(messages[i+1])

					// Find which tool_use IDs have matching tool_results
					matchedIDs := make(map[string]bool)
					for _, id := range toolResultIDs {
						matchedIDs[id] = true
					}

					// Filter out unmatched tool_use blocks from this message
					filteredMsg := filterToolUse(msg, matchedIDs)
					if hasContent(filteredMsg) {
						result = append(result, filteredMsg)
					}
					continue
				} else {
					// No following user message with tool_results - remove all tool_use blocks
					filteredMsg := filterToolUse(msg, nil)
					if hasContent(filteredMsg) {
						result = append(result, filteredMsg)
					}
					continue
				}
			}
		}

		result = append(result, msg)
	}

	return result
}

// extractToolUseIDs returns all tool_use IDs from an assistant message.
func extractToolUseIDs(msg anthropic.MessageParam) []string {
	var ids []string
	for _, block := range msg.Content {
		if block.OfToolUse != nil {
			ids = append(ids, block.OfToolUse.ID)
		}
	}
	return ids
}

// extractToolResultIDs returns all tool_result IDs from a user message.
func extractToolResultIDs(msg anthropic.MessageParam) []string {
	var ids []string
	for _, block := range msg.Content {
		if block.OfToolResult != nil {
			ids = append(ids, block.OfToolResult.ToolUseID)
		}
	}
	return ids
}

// filterToolUse keeps tool_use blocks whose IDs are in allowedIDs. If allowedIDs is nil, removes all tool_use.
func filterToolUse(msg anthropic.MessageParam, allowedIDs map[string]bool) anthropic.MessageParam {
	var filteredBlocks []anthropic.ContentBlockParamUnion
	for _, block := range msg.Content {
		if block.OfToolUse != nil {
			if allowedIDs != nil && allowedIDs[block.OfToolUse.ID] {
				filteredBlocks = append(filteredBlocks, block)
			}
			continue
		}
		filteredBlocks = append(filteredBlocks, block)
	}
	return anthropic.MessageParam{Role: msg.Role, Content: filteredBlocks}
}

// convertInlineDataToBlock converts inline data to the appropriate Anthropic content block.
// Supports images (jpeg, png, gif, webp), PDFs, and plain text documents.
// Returns an error for unsupported MIME types, matching Gemini's behavior of letting
// the request fail rather than silently dropping content.
func convertInlineDataToBlock(data *genai.Blob) (*anthropic.ContentBlockParamUnion, error) {
	if data == nil {
		return nil, fmt.Errorf("inline data is nil")
	}

	mediaType := data.MIMEType
	base64Data := base64.StdEncoding.EncodeToString(data.Data)

	switch {
	case mediaType == "image/jpeg" || mediaType == "image/jpg" || mediaType == "image/png" ||
		mediaType == "image/gif" || mediaType == "image/webp":
		return &anthropic.ContentBlockParamUnion{
			OfImage: &anthropic.ImageBlockParam{
				Source: anthropic.ImageBlockParamSourceUnion{
					OfBase64: &anthropic.Base64ImageSourceParam{
						MediaType: anthropic.Base64ImageSourceMediaType(mediaType),
						Data:      base64Data,
					},
				},
			},
		}, nil

	case mediaType == "application/pdf":
		return &anthropic.ContentBlockParamUnion{
			OfDocument: &anthropic.DocumentBlockParam{
				Source: anthropic.DocumentBlockParamSourceUnion{
					OfBase64: &anthropic.Base64PDFSourceParam{
						Data: base64Data,
					},
				},
			},
		}, nil

	case strings.HasPrefix(mediaType, "text/"):
		return &anthropic.ContentBlockParamUnion{
			OfDocument: &anthropic.DocumentBlockParam{
				Source: anthropic.DocumentBlockParamSourceUnion{
					OfText: &anthropic.PlainTextSourceParam{
						Data: string(data.Data),
					},
				},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported inline data MIME type for Anthropic: %s", mediaType)
	}
}

// hasContent returns true if the message has at least one content block.
func hasContent(msg anthropic.MessageParam) bool {
	return len(msg.Content) > 0
}
