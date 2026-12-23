import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { AppConfigService } from '../config/app-config.service';

export interface StepResponse {
  step: string;
  text: string;
  routing_decision?: string;
  plan?: string[];
  evaluation?: string;
}

export type StepStreamEvent =
  | { type: 'start'; step: string }
  | { type: 'chunk'; text: string }
  | { type: 'metrics'; duration_ms: number; ttfb_ms: number; tokens: number }
  | { type: 'end' };

// CORE unified API types
export interface UserIntent {
  type: 'task' | 'conversation' | 'question' | 'clarification';
  description: string;
  confidence: number;
  requires_tools: boolean;
  tools_needed: string[];
  context_retrieved?: string;
  ambiguities: string[];
}

export interface PlanStep {
  id: string;
  name: string;
  description: string;
  tool?: string;
  params: Record<string, any>;
  dependencies: string[];
  requires_hitl: boolean;
  retry_policy: { max_attempts: number; backoff_seconds: number };
  status: 'pending' | 'running' | 'completed' | 'failed' | 'skipped';
  started_at?: string;
  completed_at?: string;
}

export interface ExecutionPlan {
  id: string;
  goal: string;
  steps: PlanStep[];
  created_at: string;
  updated_at: string;
  revision: number;
  reasoning: string;
}

export interface StepResult {
  step_id: string;
  status: 'success' | 'failure' | 'partial';
  outputs: Record<string, any>;
  artifacts: string[];
  logs: string[];
  error?: string;
  attempt: number;
  duration_seconds: number;
}

export interface EvaluationResult {
  overall_status: 'success' | 'failure' | 'needs_revision' | 'needs_retry';
  confidence: number;
  meets_requirements: boolean;
  quality_score: number;
  feedback: string;
  next_action: 'finalize' | 'retry_step' | 'revise_plan' | 'ask_user';
  retry_step_id?: string;
  revision_suggestions: string[];
}

export interface COREState {
  run_id: string;
  conversation_id?: string;
  user_id?: string;
  user_input: string;
  intent?: UserIntent;
  plan?: ExecutionPlan;
  step_results: StepResult[];
  current_step_id?: string;
  eval_result?: EvaluationResult;
  response?: string;
  current_node: string;
  execution_history: string[];
  errors: string[];
  warnings: string[];
  started_at: string;
  updated_at: string;
  completed_at?: string;
  config: Record<string, any>;
  held_step_ids?: string[];
  loop?: string;
}

export interface RunRequest {
  input: string;
  config?: Record<string, any>;
  conversation_id?: string;
  user_id?: string;
}

export interface RunResponse {
  run_id: string;
  status: string;
  message: string;
}

/** A step the engine held instead of running. `effect` comes from CORE; the
 *  other text (name, description, params, target) was written by the model. */
export interface HeldStep {
  step_id: string;
  step_name: string;
  description: string;
  tool?: string;
  capability_id: string;
  side_effect: string;
  reason: 'write' | 'requires_hitl';
  target: string;
  effect: string;
  params: Record<string, unknown>;
  /** Digest of the exact tool and params; approving it approves only this. */
  action_id: string;
}

export interface ConfirmationRequiredEvent {
  event: 'confirmation_required';
  run_id: string;
  steps: HeldStep[];
  waiting_steps: string[];
  timestamp: string;
}

export type COREStreamEvent =
  | ConfirmationRequiredEvent
  | { event: 'start'; run_id: string; timestamp: string }
  | { event: 'node_start'; node: string; timestamp: string }
  | { event: 'node_complete'; node: string; timestamp: string }
  | { event: 'intent_classified'; intent_type: string; confidence: number; timestamp: string }
  | { event: 'plan_created'; goal: string; reasoning: string; steps_count: number; steps: Array<{ name: string; description: string; tool?: string; requires_hitl: boolean }>; timestamp: string }
  | { event: 'step_executed'; step_id: string; status: string; outputs: Record<string, any>; artifacts: string[]; logs: string[]; error?: string; duration_seconds: number; timestamp: string }
  | { event: 'evaluation_complete'; overall_status: string; confidence: number; quality_score: number; timestamp: string }
  | { event: 'complete'; status: string; response: string; timestamp: string; loop?: string }
  | { event: 'gate'; gate_outcome: string; gate_message?: string; timestamp: string }
  | { event: 'paused' | 'aborted'; run_id: string; loop?: string; timestamp: string }
  | { event: 'error'; error: string; timestamp: string };

@Injectable({ providedIn: 'root' })
export class EngineService {
  constructor(
    private readonly http: HttpClient,
    private readonly cfg: AppConfigService
  ) {}

  /** Per-step CORE entry base (provider-agnostic; resolved from app config). */
  private get api(): string { return `${this.cfg.apiBaseUrl}/core`; }
  /** Unified engine run base. */
  private get engineApi(): string { return `${this.cfg.apiBaseUrl}/engine`; }

  entry(payload: { message_id: string; user_input: string; model?: string }): Observable<unknown> {
    return this.http.post(`${this.api}`, payload);
  }

  comprehension(payload: { message_id: string; user_input: string; model?: string }): Observable<StepResponse> {
    return this.http.post<StepResponse>(`${this.api}/comprehension`, payload);
  }

  orchestration(payload: {
    message_id: string;
    user_input: string;
    model?: string;
    comprehension_text?: string;
    comprehension_route?: string;
  }): Observable<StepResponse> {
    return this.http.post<StepResponse>(`${this.api}/orchestration`, payload);
  }

  reasoning(payload: {
    message_id: string;
    user_input: string;
    model?: string;
    comprehension_text?: string;
    orchestration_text?: string;
    orchestration_plan?: string[];
  }): Observable<StepResponse> {
    return this.http.post<StepResponse>(`${this.api}/reasoning`, payload);
  }

  evaluation(payload: {
    message_id: string;
    user_input: string;
    model?: string;
    comprehension_text?: string;
    orchestration_text?: string;
    orchestration_plan?: string[];
    reasoning_text?: string;
  }): Observable<StepResponse> {
    return this.http.post<StepResponse>(`${this.api}/evaluation`, payload);
  }

  private sse<T extends StepStreamEvent>(url: string, payload: unknown): Observable<T> {
    return this.streamEvents<T>(url, { method: 'POST', body: JSON.stringify(payload) });
  }

  /** Read a Server-Sent Events response. Unsubscribing aborts the request. */
  public streamEvents<T>(url: string, init: RequestInit = {}): Observable<T> {
    return new Observable<T>((observer) => {
      const controller = new AbortController();
      const read = async () => {
        // Raw fetch (SSE) bypasses the HttpClient API-key interceptor — attach manually.
        const headers = { 'Content-Type': 'application/json', 'X-API-Key': this.cfg.apiKey };
        const response = await fetch(url, { ...init, headers, signal: controller.signal });
        if (!response.ok || !response.body) {
          const body = await response.json().catch(() => null);
          const detail = typeof body?.detail === 'string' ? body.detail : response.statusText;
          throw new Error(`HTTP ${response.status}: ${detail}`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        // An event can arrive in several reads: keep the unfinished tail.
        let buffer = '';
        for (;;) {
          const { value, done } = await reader.read();
          buffer += done ? '\n\n' : decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop() ?? '';
          for (const part of parts) {
            const trimmed = part.trim();
            if (!trimmed.startsWith('data:')) {continue;}
            const jsonStr = trimmed.replace(/^data:\s*/, '');
            if (!jsonStr || jsonStr === '[DONE]') {continue;}
            let event: T;
            try {
              event = JSON.parse(jsonStr) as T;
            } catch (e) {
              console.warn('Failed to parse SSE event:', jsonStr, e);
              continue;
            }
            observer.next(event);
          }
          if (done) { observer.complete(); return; }
        }
      };
      read().catch((err) => observer.error(err));
      return () => controller.abort();
    });
  }

  comprehensionStream(
    payload: { message_id: string; user_input: string; model?: string }
  ): Observable<StepStreamEvent> {
    return this.sse<StepStreamEvent>(`${this.api}/comprehension/stream`, payload);
  }

  orchestrationStream(payload: {
    message_id: string; user_input: string; model?: string;
    comprehension_text?: string; comprehension_route?: string;
  }): Observable<StepStreamEvent> {
    return this.sse<StepStreamEvent>(`${this.api}/orchestration/stream`, payload);
  }

  reasoningStream(payload: {
    message_id: string; user_input: string; model?: string;
    comprehension_text?: string; orchestration_text?: string; orchestration_plan?: string[];
  }): Observable<StepStreamEvent> {
    return this.sse<StepStreamEvent>(`${this.api}/reasoning/stream`, payload);
  }

  evaluationStream(payload: {
    message_id: string; user_input: string; model?: string;
    comprehension_text?: string; orchestration_text?: string; orchestration_plan?: string[]; reasoning_text?: string;
  }): Observable<StepStreamEvent> {
    return this.sse<StepStreamEvent>(`${this.api}/evaluation/stream`, payload);
  }

  // ==========================================
  // Unified CORE Engine API
  // ==========================================

  /**
   * Run the complete CORE pipeline (Comprehension → Orchestration → Reasoning → Evaluation → Conversation).
   * This executes the full graph synchronously and returns the final state.
   */
  runCore(request: RunRequest): Observable<RunResponse> {
    return this.http.post<RunResponse>(`${this.engineApi}/run`, request);
  }

  /**
   * Get the current state of a CORE execution run.
   */
  getRunState(runId: string): Observable<COREState> {
    return this.http.get<COREState>(`${this.engineApi}/runs/${runId}`);
  }

  /**
   * Stream real-time execution updates for a CORE run via Server-Sent Events.
   * This provides visibility into each node as it executes.
   */
  streamCoreRun(
    input: string,
    conversationId?: string,
    config?: Record<string, unknown>
  ): Observable<Record<string, unknown>> {
    return new Observable<Record<string, unknown>>((observer) => {
      fetch(`${this.engineApi}/run/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-API-Key': this.cfg.apiKey
        },
        body: JSON.stringify({
          input,
          conversation_id: conversationId,
          config: config ?? {}
        })
      })
        .then((response) => {
          if (!response.ok || !response.body) {
            observer.error(`HTTP ${response.status}: ${response.statusText}`);
            return;
          }
          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          const readChunk = () => {
            reader.read().then(({ value, done }) => {
              if (done) {
                observer.complete();
                return;
              }
              const text = decoder.decode(value, { stream: true });
              for (const part of text.split('\n\n')) {
                const trimmed = part.trim();
                if (!trimmed.startsWith('data:')) { continue; }
                const jsonStr = trimmed.replace(/^data:\s*/, '');
                if (!jsonStr || jsonStr === '[DONE]') { continue; }
                try {
                  observer.next(JSON.parse(jsonStr) as Record<string, unknown>);
                } catch (e) {
                  console.warn('Failed to parse engine SSE event:', jsonStr, e);
                }
              }
              readChunk();
            });
          };
          readChunk();
        })
        .catch((err) => observer.error(err));
    });
  }

  pauseRun(runId: string): Observable<{ run_id: string; paused: boolean; loop: string }> {
    return this.http.post<{ run_id: string; paused: boolean; loop: string }>(
      `${this.engineApi}/runs/${runId}/pause`,
      {}
    );
  }

  abortRun(runId: string): Observable<{ run_id: string; aborted: boolean; loop: string }> {
    return this.http.post<{ run_id: string; aborted: boolean; loop: string }>(
      `${this.engineApi}/runs/${runId}/abort`,
      {}
    );
  }

  grantHitl(
    runId: string,
    stepIds: string[]
  ): Observable<{ run_id: string; hitl_grants: string[]; held_step_ids?: string[] }> {
    return this.http.post<{ run_id: string; hitl_grants: string[]; held_step_ids?: string[] }>(
      `${this.engineApi}/runs/${runId}/hitl/grant`,
      { step_ids: stepIds }
    );
  }

  steerRun(runId: string, text: string): Observable<{ run_id: string; steer_notes: string[] }> {
    return this.http.post<{ run_id: string; steer_notes: string[] }>(
      `${this.engineApi}/runs/${runId}/steer`,
      { text }
    );
  }

  resumeRun(runId: string): Observable<{ run_id: string; response?: string; loop: string; held_step_ids?: string[] }> {
    return this.http.post<{ run_id: string; response?: string; loop: string; held_step_ids?: string[] }>(
      `${this.engineApi}/runs/${runId}/resume`,
      {}
    );
  }

  streamCoreExecution(runId: string, userInput: string): Observable<COREStreamEvent> {
    const url = `${this.engineApi}/runs/${runId}/stream?user_input=${encodeURIComponent(userInput)}`;
    return this.streamEvents<COREStreamEvent>(url, { method: 'GET' });
  }

  /**
   * Carry out the held steps the user approved, as a new run with the same plan.
   * Send only the action ids that were shown: anything else is held again.
   */
  approveHeldSteps(runId: string, actionIds: string[]): Observable<COREStreamEvent> {
    return this.streamEvents<COREStreamEvent>(
      `${this.engineApi}/runs/${encodeURIComponent(runId)}/approve`,
      { method: 'POST', body: JSON.stringify({ approved_actions: actionIds }) }
    );
  }

  /**
   * Delete a completed run from memory.
   */
  deleteRun(runId: string): Observable<{ message: string }> {
    return this.http.delete<{ message: string }>(`${this.engineApi}/runs/${runId}`);
  }

  /**
   * List all active CORE runs.
   */
  listRuns(): Observable<{ total_runs: number; runs: Record<string, any> }> {
    return this.http.get<{ total_runs: number; runs: Record<string, any> }>(`${this.engineApi}/runs`);
  }
}


