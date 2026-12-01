package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	pb "github.com/thouartmammal/llm_inference_server/gateway"
	"google.golang.org/grpc"
)

type fakeTokenizer struct {
	mu      sync.Mutex
	encoded string
}

func (f *fakeTokenizer) EncodePrompt(input string) ([]int32, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.encoded = input
	return []int32{10, 11}, nil
}

func (*fakeTokenizer) Decode(ids []int) (string, error) {
	return strings.Repeat("x", len(ids)), nil
}

type fakeWorker struct {
	calls               []*pb.ScheduleTaskBatch
	cancelledIDs        []string
	finishAt            int
	waitForCancellation bool
	reverseResponses    bool
	started             chan struct{}
}

func (f *fakeWorker) ScheduleTask(ctx context.Context, batch *pb.ScheduleTaskBatch, _ ...grpc.CallOption) (*pb.ScheduleTaskResponse, error) {
	f.calls = append(f.calls, batch)
	if f.waitForCancellation {
		close(f.started)
		<-ctx.Done()
		return nil, ctx.Err()
	}
	finished := f.finishAt != 0 && len(f.calls) >= f.finishAt
	response := &pb.ScheduleTaskResponse{}
	for index, request := range batch.Requests {
		response.SampledTokens = append(response.SampledTokens, &pb.SampledToken{
			RequestId: request.GetRequestId(),
			TokenId:   int32(20 + len(f.calls) + index*10),
			Finished:  finished,
		})
	}
	if f.reverseResponses {
		for left, right := 0, len(response.SampledTokens)-1; left < right; left, right = left+1, right-1 {
			response.SampledTokens[left], response.SampledTokens[right] = response.SampledTokens[right], response.SampledTokens[left]
		}
	}
	return response, nil
}

func (f *fakeWorker) CancelGeneration(_ context.Context, request *pb.CancelGenerationRequest, _ ...grpc.CallOption) (*pb.CancelGenerationResponse, error) {
	f.cancelledIDs = append(f.cancelledIDs, request.GetRequestId())
	return &pb.CancelGenerationResponse{CacheReleased: true}, nil
}

func TestGenerateStreamsTokensAndPassesPromptToTokenizer(t *testing.T) {
	worker := &fakeWorker{finishAt: 2}
	tok := &fakeTokenizer{}
	app := &gateway{
		worker:          worker,
		tokenizer:       tok,
		maxOutputTokens: 512,
	}

	request := httptest.NewRequest(
		http.MethodPost,
		"/generate",
		strings.NewReader(`{"prompt":"What is a KV cache?"}`),
	)
	response := httptest.NewRecorder()
	app.generate(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", response.Code, http.StatusOK, response.Body)
	}
	if got, want := tok.encoded, "What is a KV cache?"; got != want {
		t.Fatalf("tokenizer input = %q, want %q", got, want)
	}
	if len(worker.calls) != 2 {
		t.Fatalf("worker calls = %d, want 2", len(worker.calls))
	}
	if got := worker.calls[0].Requests[0].GetPhase(); got != pb.Phase_PREFILL {
		t.Fatalf("first phase = %v, want PREFILL", got)
	}
	if got := worker.calls[1].Requests[0].GetPhase(); got != pb.Phase_DECODE {
		t.Fatalf("second phase = %v, want DECODE", got)
	}
	if got := worker.calls[1].Requests[0].GetTokenIds(); len(got) != 1 || got[0] != 21 {
		t.Fatalf("decode token IDs = %v, want [21]", got)
	}
	if len(worker.cancelledIDs) != 0 {
		t.Fatalf("completed generation triggered cleanup: %v", worker.cancelledIDs)
	}

	lines := strings.Split(strings.TrimSpace(response.Body.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("stream events = %d, want 2; body: %s", len(lines), response.Body)
	}
	var first, second tokenEvent
	if err := json.Unmarshal([]byte(lines[0]), &first); err != nil {
		t.Fatalf("decode first event: %v", err)
	}
	if err := json.Unmarshal([]byte(lines[1]), &second); err != nil {
		t.Fatalf("decode second event: %v", err)
	}
	if first.Finished || !second.Finished {
		t.Fatalf("finished values = [%t, %t], want [false, true]", first.Finished, second.Finished)
	}
	if first.RequestID == "" || first.RequestID != second.RequestID {
		t.Fatalf("request IDs = [%q, %q], want same non-empty ID", first.RequestID, second.RequestID)
	}
	if first.Text != "x" || second.Text != "xx" {
		t.Fatalf("streamed text snapshots = [%q, %q], want [x, xx]", first.Text, second.Text)
	}
}

func TestGenerateCancelsWorkerWhenOutputLimitIsReached(t *testing.T) {
	worker := &fakeWorker{}
	app := &gateway{
		worker:          worker,
		tokenizer:       &fakeTokenizer{},
		maxOutputTokens: 8,
	}
	request := httptest.NewRequest(
		http.MethodPost,
		"/generate",
		strings.NewReader(`{"prompt":"test","max_output_tokens":1}`),
	)
	response := httptest.NewRecorder()

	app.generate(response, request)

	if len(worker.calls) != 1 {
		t.Fatalf("worker calls = %d, want 1", len(worker.calls))
	}
	if len(worker.cancelledIDs) != 1 || worker.cancelledIDs[0] != worker.calls[0].Requests[0].GetRequestId() {
		t.Fatalf("cancelled request IDs = %v, want generated worker request ID", worker.cancelledIDs)
	}
	var event tokenEvent
	if err := json.Unmarshal(bytes.TrimSpace(response.Body.Bytes()), &event); err != nil {
		t.Fatalf("decode stream event: %v", err)
	}
	if !event.Finished {
		t.Fatal("final event finished = false, want true at output limit")
	}
}

func TestGenerateCleansWorkerCacheWhenClientCancels(t *testing.T) {
	worker := &fakeWorker{
		waitForCancellation: true,
		started:             make(chan struct{}),
	}
	app := &gateway{
		worker:          worker,
		tokenizer:       &fakeTokenizer{},
		maxOutputTokens: 8,
	}
	ctx, cancel := context.WithCancel(context.Background())
	request := httptest.NewRequest(
		http.MethodPost,
		"/generate",
		strings.NewReader(`{"prompt":"test"}`),
	).WithContext(ctx)
	response := httptest.NewRecorder()
	done := make(chan struct{})
	go func() {
		defer close(done)
		app.generate(response, request)
	}()

	<-worker.started
	cancel()
	<-done

	if len(worker.cancelledIDs) != 1 || worker.cancelledIDs[0] != worker.calls[0].Requests[0].GetRequestId() {
		t.Fatalf("cancelled request IDs = %v, want active worker request ID", worker.cancelledIDs)
	}
}

func TestGenerateRejectsEmptyPrompt(t *testing.T) {
	app := &gateway{
		worker:    &fakeWorker{},
		tokenizer: &fakeTokenizer{},
	}
	request := httptest.NewRequest(http.MethodPost, "/generate", strings.NewReader(`{"prompt":"  "}`))
	response := httptest.NewRecorder()

	app.generate(response, request)

	if response.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusBadRequest)
	}
}

func TestGenerateGroupsRequestsIntoFixedStaticBatch(t *testing.T) {
	worker := &fakeWorker{finishAt: 2, reverseResponses: true}
	app := &gateway{
		worker:          worker,
		tokenizer:       &fakeTokenizer{},
		maxOutputTokens: 8,
		staticBatchSize: 2,
		staticBatchWait: time.Second,
	}

	responses := []*httptest.ResponseRecorder{
		httptest.NewRecorder(),
		httptest.NewRecorder(),
	}
	done := make(chan struct{}, len(responses))
	for index := range responses {
		go func(index int) {
			defer func() { done <- struct{}{} }()
			request := httptest.NewRequest(
				http.MethodPost,
				"/generate",
				strings.NewReader(`{"prompt":"test"}`),
			)
			app.generate(responses[index], request)
		}(index)
	}
	for range responses {
		<-done
	}

	if len(worker.calls) != 2 {
		t.Fatalf("worker calls = %d, want prefill and decode", len(worker.calls))
	}
	for callIndex, call := range worker.calls {
		if len(call.Requests) != 2 {
			t.Fatalf("worker call %d contains %d requests, want 2", callIndex, len(call.Requests))
		}
		wantPhase := pb.Phase_PREFILL
		if callIndex == 1 {
			wantPhase = pb.Phase_DECODE
		}
		if got := call.Requests[0].GetPhase(); got != wantPhase {
			t.Fatalf("worker call %d phase = %v, want %v", callIndex, got, wantPhase)
		}
		if got := call.Requests[1].GetPhase(); got != wantPhase {
			t.Fatalf("second request in call %d phase = %v, want %v", callIndex, got, wantPhase)
		}
	}
	for index, response := range responses {
		lines := strings.Split(strings.TrimSpace(response.Body.String()), "\n")
		if len(lines) != 2 {
			t.Fatalf("response %d stream events = %d, want 2", index, len(lines))
		}
		var first, second tokenEvent
		if err := json.Unmarshal([]byte(lines[0]), &first); err != nil {
			t.Fatalf("decode response %d first event: %v", index, err)
		}
		if err := json.Unmarshal([]byte(lines[1]), &second); err != nil {
			t.Fatalf("decode response %d second event: %v", index, err)
		}
		requestIndex := -1
		for candidate, request := range worker.calls[0].Requests {
			if request.GetRequestId() == first.RequestID {
				requestIndex = candidate
				break
			}
		}
		if requestIndex < 0 {
			t.Fatalf("response %d has unknown request ID %q", index, first.RequestID)
		}
		wantFirstToken := int32(21 + requestIndex*10)
		wantSecondToken := wantFirstToken + 1
		if first.TokenID != wantFirstToken || second.TokenID != wantSecondToken {
			t.Fatalf("response %d token IDs = [%d %d], want [%d %d]", index, first.TokenID, second.TokenID, wantFirstToken, wantSecondToken)
		}
	}
}

func TestContinuousStepAdmitsPrefilledRequestToNextDecodeBatch(t *testing.T) {
	worker := &fakeWorker{finishAt: 3}
	app := &gateway{
		worker:          worker,
		tokenizer:       &fakeTokenizer{},
		rpcTimeout:      time.Second,
		maxOutputTokens: 8,
	}
	firstRecorder := httptest.NewRecorder()
	lateRecorder := httptest.NewRecorder()
	first := &generationRequest{
		id:              "first",
		promptIDs:       []int32{10, 11},
		maxOutputTokens: 8,
		ctx:             context.Background(),
		writer:          firstRecorder,
		flusher:         firstRecorder,
		done:            make(chan struct{}),
	}
	late := &generationRequest{
		id:              "late",
		promptIDs:       []int32{20},
		maxOutputTokens: 8,
		ctx:             context.Background(),
		writer:          lateRecorder,
		flusher:         lateRecorder,
		done:            make(chan struct{}),
	}

	active := app.runBatchPhase([]*generationRequest{first}, pb.Phase_PREFILL)
	if len(active) != 1 {
		t.Fatalf("active after initial prefill = %d, want 1", len(active))
	}
	active = app.runContinuousStep(active, []*generationRequest{late})

	if len(active) != 0 {
		t.Fatalf("active after completed decode step = %d, want 0", len(active))
	}
	if len(worker.calls) != 3 {
		t.Fatalf("worker calls = %d, want two prefills and one decode", len(worker.calls))
	}
	for callIndex, wantPhase := range []pb.Phase{
		pb.Phase_PREFILL,
		pb.Phase_PREFILL,
		pb.Phase_DECODE,
	} {
		if got := worker.calls[callIndex].Requests[0].GetPhase(); got != wantPhase {
			t.Fatalf("worker call %d phase = %v, want %v", callIndex, got, wantPhase)
		}
	}
	decodeRequests := worker.calls[2].GetRequests()
	if len(decodeRequests) != 2 {
		t.Fatalf("decode batch size = %d, want 2", len(decodeRequests))
	}
	if got := decodeRequests[0].GetRequestId(); got != "first" {
		t.Fatalf("first decode request ID = %q, want first", got)
	}
	if got := decodeRequests[1].GetRequestId(); got != "late" {
		t.Fatalf("second decode request ID = %q, want late", got)
	}
	if got := decodeRequests[0].GetTokenIds(); len(got) != 1 || got[0] != 21 {
		t.Fatalf("first decode token IDs = %v, want [21]", got)
	}
	if got := decodeRequests[1].GetTokenIds(); len(got) != 1 || got[0] != 22 {
		t.Fatalf("late decode token IDs = %v, want [22]", got)
	}
}

func TestMetricsEndpointExposesGatewayAndSchedulerMetrics(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()

	defaultGatewayTelemetry.handler().ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusOK)
	}
	body := rec.Body.String()
	for _, want := range []string{
		"llm_gateway_requests_total",
		"llm_gateway_time_to_first_token_seconds",
		"llm_scheduler_queue_depth",
		"llm_scheduler_worker_rpc_seconds",
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("metrics output missing %q: %s", want, body)
		}
	}
}

func TestPlaygroundRoute(t *testing.T) {
	tests := []struct {
		method string
		path   string
		status int
	}{
		{http.MethodGet, "/", http.StatusOK},
		{http.MethodPost, "/", http.StatusMethodNotAllowed},
		{http.MethodGet, "/unknown", http.StatusNotFound},
	}
	for _, tt := range tests {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			rec := httptest.NewRecorder()
			playground(rec, httptest.NewRequest(tt.method, tt.path, nil))
			if rec.Code != tt.status {
				t.Fatalf("status = %d, want %d", rec.Code, tt.status)
			}
			if tt.status == http.StatusOK {
				if got := rec.Header().Get("Content-Type"); got != "text/html; charset=utf-8" {
					t.Fatalf("Content-Type = %q", got)
				}
				if !strings.Contains(rec.Body.String(), "Inference Playground") {
					t.Fatal("playground page missing title")
				}
			}
		})
	}
}
