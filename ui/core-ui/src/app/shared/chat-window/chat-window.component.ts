import { Component, ViewChild, ElementRef, Input, Output, EventEmitter, OnChanges, SimpleChanges, NgZone, ChangeDetectionStrategy } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { MatFormFieldModule } from '@angular/material/form-field';
import { MatInputModule } from '@angular/material/input';
import { MatButtonModule } from '@angular/material/button';
import { MatIconModule } from '@angular/material/icon';
import { MatSelectModule } from '@angular/material/select';
import { CommonModule } from '@angular/common';
import { ChatService } from '../../services/chat/chat-service';
import { EngineService } from '../../services/engine/engine.service';
import { KnowledgebaseService } from '../../services/knowledgebase/knowledgebase.service';
import { KnowledgeFile } from '../../models/knowledgebase.models';
import { MarkdownModule } from 'ngx-markdown';
import { HttpClient } from '@angular/common/http';
import { ViewEncapsulation } from '@angular/core';
import { CdkTextareaAutosize, TextFieldModule } from '@angular/cdk/text-field';
import { trigger, style, transition, animate } from '@angular/animations';

@Component({
  selector: 'app-chat-window',
  standalone: true,
  imports: [
    CommonModule,
    FormsModule,
    MatFormFieldModule,
    MatInputModule,
    MatButtonModule,
    MatIconModule,
    MatSelectModule,
    MarkdownModule,
    TextFieldModule
  ],
  templateUrl: './chat-window.component.html',
  styleUrl: './chat-window.component.scss',
  encapsulation: ViewEncapsulation.None,
  changeDetection: ChangeDetectionStrategy.Eager,
  animations: [
    trigger('slideDown', [
      transition(':enter', [
        style({ height: 0, opacity: 0, overflow: 'hidden' }),
        animate('200ms ease-out', style({ height: '*', opacity: 1 }))
      ]),
      transition(':leave', [
        style({ height: '*', opacity: 1, overflow: 'hidden' }),
        animate('200ms ease-in', style({ height: 0, opacity: 0 }))
      ])
    ])
  ]
})
export class ChatWindowComponent implements OnChanges {
  @Input() conversationId?: string;
  @Input() showTitle = true; // Show title in header (true for dashboard, false for conversations page)
  @Output() conversationIdChange = new EventEmitter<string>();

  conversationTitle = ''; // Generated conversation title
  isTitleGenerating = false; // Loading state for title generation
  messages: {
    sender: 'user' | 'assistant';
    text: string;
    thinking?: string; // AI reasoning process
    isStatus?: boolean;
    thinkingExpanded?: boolean; // UI state for thinking section
  }[] = [];
  newMessage = '';
  isStreaming = false;
  statusMessage = ''; // For displaying loading/heartbeat status
  defaultThinkingExpanded = false; // Global preference for showing thinking

  // Provider + model selection.
  // The 'ollama' option value means "the active local provider" — the backend
  // routes it to whichever local provider CORE_LOCAL_PROVIDER selects (Ollama or
  // LM Studio), so only the label and model list change per machine.
  readonly providers: Array<'openai' | 'ollama' | 'anthropic'> = ['openai', 'ollama', 'anthropic'];
  selectedProvider: 'openai' | 'ollama' | 'anthropic' = 'openai';
  models: string[] = ['gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'gpt-5', 'gpt-5-mini', 'gpt-5-nano', 'o3', 'o4-mini'];
  // Anthropic chat models — registry keys the backend resolves to real API ids.
  readonly anthropicModels: string[] = ['claude-haiku-4-5', 'claude-3-5-sonnet', 'claude-3-haiku'];
  selectedModel = this.models[0];
  isPullingModel = false;
  newLocalModelName = '';
  councilOpen = false;
  councilOptIn = false;

  // Active local provider, resolved dynamically from the backend so the panel is
  // agnostic (Ollama on one machine, LM Studio on another).
  localProvider: 'ollama' | 'lmstudio' = 'ollama';
  localProviderLabel = 'Ollama';
  localSupportsPull = true;

  // Knowledgebase RAG options
  kbMode: 'none' | 'all' | 'file' = 'none';
  kbFiles: KnowledgeFile[] = [];
  kbFileId?: string;
  public useCognitiveLoop = false;
  public loopSentence = '';
  public activeRunId?: string;
  public heldStepIds: string[] = [];
  public steerText = '';
  public runIsPaused = false;

  // Reference to the scrolling container so we can auto-scroll.
  @ViewChild('scrollContainer', { static: false })
  private scrollContainer?: ElementRef<HTMLDivElement>;

  // Reference to the textarea autosize directive
  @ViewChild(CdkTextareaAutosize, { static: false })
  private autosize?: CdkTextareaAutosize;

  private readonly _apiUrl = 'http://localhost:8001';

  constructor(
    private readonly chatService: ChatService,
    private readonly http: HttpClient,
    private readonly kbService: KnowledgebaseService,
    private readonly zone: NgZone,
    private readonly engine: EngineService
  ) {
    // Load knowledgebase files for selection
    this.kbService.files$.subscribe(files => {
      this.kbFiles = files;
    });

    // Load thinking preference from localStorage
    const savedPref = localStorage.getItem('core-thinking-expanded');
    if (savedPref !== null) {
      this.defaultThinkingExpanded = savedPref === 'true';
    }

    // Resolve which local provider this machine runs (Ollama vs LM Studio) so the
    // "Local" option is labelled and behaves correctly without a code change.
    this.loadLocalProviderInfo();
  }

  private loadLocalProviderInfo(): void {
    this.http
      .get<{ provider: 'ollama' | 'lmstudio'; label: string; supports_pull: boolean }>(
        `${this._apiUrl}/local-llm/provider`
      )
      .subscribe({
        next: (info) => {
          this.localProvider = info.provider;
          this.localProviderLabel = info.label;
          this.localSupportsPull = info.supports_pull;
        },
        error: () => {
          // Keep the Ollama defaults if the probe fails.
        }
      });
  }

  onProviderChange(): void {
    if (this.selectedProvider === 'ollama') {
      this.checkLocalHealth();
      this.loadLocalModels();
    } else if (this.selectedProvider === 'openai') {
      this.models = ['gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'gpt-5', 'gpt-5-mini', 'gpt-5-nano', 'o3', 'o4-mini'];
      this.selectedModel = this.models[0];
    } else if (this.selectedProvider === 'anthropic') {
      this.models = this.anthropicModels;
      this.selectedModel = this.models[0];
    }
  }

  private loadLocalModels(): void {
    // Provider-aware fallback: LM Studio models are loaded in-app (no fixed
    // default), so fall back to a neutral placeholder rather than an Ollama tag.
    const fallback = this.localProvider === 'lmstudio' ? ['local-model'] : ['gpt-oss:20b'];
    this.http.get<{ provider?: string; models: Array<{ name: string }> }>(`${this._apiUrl}/local-llm/models`).subscribe({
      next: (res) => {
        if (res.provider === 'ollama' || res.provider === 'lmstudio') {
          this.localProvider = res.provider;
          this.localProviderLabel = res.provider === 'lmstudio' ? 'LM Studio' : 'Ollama';
        }
        this.models = (res.models || []).map((m) => m.name);
        if (this.models.length === 0) {
          this.models = fallback;
        }
        this.selectedModel = this.models[0];
      },
      error: () => {
        // Fallback sensible default; user can still type
        this.models = fallback;
        this.selectedModel = this.models[0];
      }
    });
  }

  private checkLocalHealth(): void {
    this.http.get<{ status: string }>(`${this._apiUrl}/local-llm/health`).subscribe({
      next: () => {
        // no-op when healthy
      },
      error: () => {
        // Surface a lightweight inline message for visibility
        this.messages.push({ sender: 'assistant', text: 'Local LLM service is not reachable. Start Docker or select OpenAI.', thinking: '', thinkingExpanded: false });
      }
    });
  }

  pullLocalModel(): void {
    if (this.selectedProvider !== 'ollama' || !this.selectedModel || this.isPullingModel) {return;}
    this.isPullingModel = true;
    const name = this.selectedModel;
    this.messages.push({ sender: 'assistant', text: `Pulling local model: ${name} …`, thinking: '', thinkingExpanded: false });
    this.http.post<{ status: string }>(`${this._apiUrl}/local-llm/pull`, { name }).subscribe({
      next: () => {
        this.messages.push({ sender: 'assistant', text: `Model ready: ${name}`, thinking: '', thinkingExpanded: false });
        this.isPullingModel = false;
        this.loadLocalModels();
      },
      error: (err) => {
        this.messages.push({ sender: 'assistant', text: `Model pull failed: ${err?.error || err}`, thinking: '', thinkingExpanded: false });
        this.isPullingModel = false;
      }
    });
  }

  pullArbitraryLocalModel(): void {
    if (this.selectedProvider !== 'ollama' || this.isPullingModel) {return;}
    const name = (this.newLocalModelName || '').trim();
    if (!name) {return;}
    this.isPullingModel = true;
    this.messages.push({ sender: 'assistant', text: `Pulling local model: ${name} …`, thinking: '', thinkingExpanded: false });
    this.http.post<{ status: string; already_present?: boolean }>(`${this._apiUrl}/local-llm/pull`, { name }).subscribe({
      next: (res) => {
        const suffix = res?.already_present ? ' (already present)' : '';
        this.messages.push({ sender: 'assistant', text: `Model ready: ${name}${suffix}`, thinking: '', thinkingExpanded: false });
        // Ensure it appears in the dropdown and select it
        if (!this.models.includes(name)) {
          this.models = [name, ...this.models];
        }
        this.selectedModel = name;
        this.isPullingModel = false;
        this.newLocalModelName = '';
      },
      error: (err) => {
        this.messages.push({ sender: 'assistant', text: `Model pull failed: ${err?.error || err}`, thinking: '', thinkingExpanded: false });
        this.isPullingModel = false;
      }
    });
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (changes['conversationId'] && !changes['conversationId'].firstChange) {
      // First send creates a conversation and the parent writes the new id back
      // while the turn is still streaming. Reloading history here would wipe
      // the in-flight user/assistant bubbles.
      if (this.isStreaming) {
        return;
      }
      // When the conversation id changes, reset local message list
      this.messages = [];
      this.chatService.clearMessages();

      // If a valid conversation id is provided, load its history.
      if (this.conversationId) {
        this.http
          .get<{ id: string; title?: string; messages: { role: string; content: string; thinking?: string }[] }>(`${this._apiUrl}/conversations/${this.conversationId}`)
          .subscribe((data) => {
            const mapped = data.messages.map((m) => ({
              sender: m.role as 'user' | 'assistant',
              text: m.content,
              thinking: m.thinking || '',
              thinkingExpanded: this.defaultThinkingExpanded
            }));

            // Update conversation title
            this.conversationTitle = data.title || '';

            // Update local display
            this.messages = mapped;

            // Sync with ChatService history so that subsequent API calls have
            // the full context.
            this.chatService.clearMessages();
            mapped.forEach((msg) =>
              this.chatService.addMessage({
                role: msg.sender,
                content: msg.text
              })
            );

            this.scrollToBottom();
          });
      }
    }
  }

  sendMessage(): void {
    const content = this.newMessage.trim();
    if (!content) {return;}
    const run = (convId?: string) => {
      this.messages.push({ sender: 'user', text: content, thinking: '', thinkingExpanded: false });
      this.newMessage = '';

      const assistantIdx = this.messages.push({
        sender: 'assistant',
        text: '',
        thinking: '',
        thinkingExpanded: this.defaultThinkingExpanded
      }) - 1;

      this.isStreaming = true;
      this.loopSentence = this.useCognitiveLoop ? 'Phase: comprehension' : '';
      this.heldStepIds = [];
      this.runIsPaused = false;
      if (this.useCognitiveLoop) {
        this._sendCognitiveTurn(content, assistantIdx, convId ?? this.conversationId);
        this.scrollToBottom();
        return;
      }
      this.chatService
        .sendMessage(content, this.selectedModel, convId ?? this.conversationId, {
          kbMode: this.kbMode,
          kbFileId: this.kbMode === 'file' ? this.kbFileId : undefined,
          provider: this.selectedProvider
        })
        .subscribe({
          next: (jsonStr) => {
            this.zone.run(() => {
              try {
                const event = JSON.parse(jsonStr);
                const eventType = event.type || 'message';
                const eventData = typeof event.data === 'string' ? JSON.parse(event.data) : event.data;

                // Handle conversation ID metadata
                if (eventData?.meta?.conversation_id) {
                  this.conversationId = eventData.meta.conversation_id;
                  this.conversationIdChange.emit(this.conversationId);
                  return;
                }

                // Handle different event types
                switch (eventType) {
                  case 'message': {
                    // Regular message delta (actual response content)
                    const token = eventData?.delta ?? '';
                    this.messages[assistantIdx].text += token;
                    this.statusMessage = ''; // Clear status once we get content
                    break;
                  }

                  case 'thinking': {
                    // AI reasoning process delta
                    const thinkingToken = eventData?.delta ?? '';
                    if (!this.messages[assistantIdx].thinking) {
                      this.messages[assistantIdx].thinking = '';
                    }
                    this.messages[assistantIdx].thinking! += thinkingToken;
                    break;
                  }

                  case 'status':
                    // Status update (e.g., "Connecting to model...")
                    this.statusMessage = eventData?.message || 'Processing...';
                    break;

                  case 'heartbeat':
                    // Periodic heartbeat during slow operations
                    this.statusMessage = eventData?.message || `Generating response... (${eventData?.elapsed || 0}s)`;
                    break;

                  case 'warning':
                    // Non-fatal warning (e.g., KB retrieval failed)
                    console.warn('Chat warning:', eventData?.message);
                    // Could show a toast notification here
                    break;

                  case 'error':
                    // Error event
                    this.messages[assistantIdx].text = `[error] ${eventData?.message || eventData?.error || 'Unknown error'}`;
                    this.statusMessage = '';
                    break;
                }

                this.scrollToBottom();
              } catch (err) {
                console.error('Failed to parse SSE event:', err, jsonStr);
              }
            });
          },
          error: (err) => {
            this.zone.run(() => {
              this.messages[assistantIdx].text = `[error] ${err}`;
              this.isStreaming = false;
              this.statusMessage = '';
              this.scrollToBottom();
            });
          },
          complete: () => {
            this.zone.run(() => {
              this.isStreaming = false;
              this.statusMessage = '';
              this.scrollToBottom();

              // After first response completes, poll for title
              if (this.messages.filter(m => m.sender === 'assistant').length === 1) {
                this.isTitleGenerating = true;
                this.pollForTitle();
              }
            });
          }
        });

      this.scrollToBottom();
    };

    // If we don't yet have a conversation id, create one first to avoid race
    // conditions when users send multiple rapid messages.
    if (!this.conversationId) {
      this.http.post<{ id: string }>(`${this._apiUrl}/conversations/`, {}).subscribe({
        next: (res) => {
          this.conversationId = res.id;
          this.conversationIdChange.emit(this.conversationId);
          run(this.conversationId);
        },
        error: () => {
          this.loopSentence = 'Could not start a conversation.';
          this.statusMessage = 'Could not start a conversation.';
        }
      });
    } else {
      run(this.conversationId);
    }
  }

  public abortActiveRun(): void {
    if (!this.activeRunId) {
      return;
    }
    this.engine.abortRun(this.activeRunId).subscribe({
      next: (result) => {
        this.loopSentence = result.loop;
        this.isStreaming = false;
        this.runIsPaused = false;
      },
      error: () => {
        this.loopSentence = 'Could not abort the current run.';
      }
    });
  }

  public get runPaused(): boolean {
    return this.runIsPaused || this.loopSentence === 'Paused';
  }

  public resumeActiveRun(): void {
    if (!this.activeRunId || !this.runPaused) {
      return;
    }
    this.engine.resumeRun(this.activeRunId).subscribe({
      next: (result) => {
        const last = [...this.messages].reverse().find((msg) => msg.sender === 'assistant');
        if (last && result.response) {
          last.text = result.response;
        }
        this.loopSentence = result.loop;
        this.heldStepIds = this.heldStepsFromPayload(result, result.response);
        this.isStreaming = false;
        this.runIsPaused = false;
      },
      error: () => {
        this.loopSentence = 'Could not resume the current run.';
        this.runIsPaused = true;
      }
    });
  }

  public pauseActiveRun(): void {
    if (!this.activeRunId) {
      return;
    }
    this.engine.pauseRun(this.activeRunId).subscribe({
      next: (result) => {
        this.loopSentence = result.loop || 'Paused';
        this.runIsPaused = true;
      },
      error: () => {
        this.loopSentence = 'Could not pause the current run.';
      }
    });
  }

  public steerActiveRun(): void {
    const text = this.steerText.trim();
    if (!this.activeRunId || !text) {
      return;
    }
    this.engine.steerRun(this.activeRunId, text).subscribe({
      next: () => {
        this.loopSentence = `Steer recorded: ${text}`;
        this.steerText = '';
      },
      error: () => {
        this.loopSentence = 'Could not steer the current run.';
      }
    });
  }

  public heldStepsFromPayload(
    payload: { held_step_ids?: unknown },
    response?: string
  ): string[] {
    const raw = payload['held_step_ids'];
    if (Array.isArray(raw)) {
      return raw
        .filter((id): id is string => typeof id === 'string')
        .map((id) => id.trim())
        .filter(Boolean);
    }
    const match = (response ?? '').match(/approval:\s*([^.]+)/i);
    if (!match) {
      return [];
    }
    return match[1].split(',').map((part) => part.trim()).filter(Boolean);
  }

  public approveHeldSteps(): void {
    if (!this.activeRunId || this.heldStepIds.length === 0) {
      return;
    }
    const runId = this.activeRunId;
    this.engine.grantHitl(runId, this.heldStepIds).subscribe({
      next: () => {
        this.engine.resumeRun(runId).subscribe({
          next: (result) => {
            const last = [...this.messages].reverse().find((msg) => msg.sender === 'assistant');
            if (last && result.response) {
              last.text = result.response;
            }
            this.loopSentence = result.loop;
            this.heldStepIds = this.heldStepsFromPayload(result, result.response);
          },
          error: () => {
            this.loopSentence = 'Could not resume the approved run.';
          }
        });
      },
      error: () => {
        this.loopSentence = 'Could not approve the held steps.';
      }
    });
  }

  private _sendCognitiveTurn(
    content: string,
    assistantIdx: number,
    conversationId?: string
  ): void {
    this.engine.streamCoreRun(content, conversationId, {
      provider: this.selectedProvider,
      model: this.selectedModel,
      council_opt_in: this.councilOptIn
    }).subscribe({
      next: (event) => {
        this.zone.run(() => {
          const kind = String(event['event'] || '');
          if (typeof event['run_id'] === 'string') {
            this.activeRunId = event['run_id'];
          }
          if (typeof event['loop'] === 'string') {
            this.loopSentence = event['loop'];
          } else if (typeof event['message'] === 'string') {
            this.loopSentence = event['message'];
          } else if (typeof event['node'] === 'string') {
            this.loopSentence = `Phase: ${event['node']}`;
          }
          if (this.loopSentence === 'Paused') {
            this.runIsPaused = true;
          } else if (kind === 'aborted' || this.loopSentence === 'Aborted') {
            this.runIsPaused = false;
          }
          const assistant = this.messages[assistantIdx];
          if (!assistant) {
            return;
          }
          if (kind === 'thinking' && typeof event['message'] === 'string') {
            assistant.thinking =
              (assistant.thinking || '') + `${event['message']}\n`;
          }
          if (kind === 'result' && typeof event['response'] === 'string') {
            assistant.text = event['response'];
            this.heldStepIds = this.heldStepsFromPayload(event, event['response']);
          }
          if (kind === 'error') {
            assistant.text = `[error] ${event['error'] || 'Engine error'}`;
          }
          this.scrollToBottom();
        });
      },
      error: (err) => {
        this.zone.run(() => {
          const detail = typeof err === 'string' ? err : (err?.message || 'Engine error');
          if (this.messages[assistantIdx]) {
            this.messages[assistantIdx].text = `[error] ${detail}`;
          }
          this.loopSentence = 'Could not continue the cognitive loop.';
          this.isStreaming = false;
        });
      },
      complete: () => {
        this.zone.run(() => {
          this.isStreaming = false;
          this.scrollToBottom();
          if (this.conversationId) {
            this.conversationIdChange.emit(this.conversationId);
          }
        });
      }
    });
  }

  onEnterKey(event: Event): void {
    // Cast to KeyboardEvent for type safety
    const keyboardEvent = event as KeyboardEvent;
    // Send message on Enter, but allow Shift+Enter for new lines
    if (keyboardEvent.key === 'Enter' && !keyboardEvent.shiftKey) {
      event.preventDefault();
      this.sendMessage();
    }
  }

  toggleThinking(messageIndex: number): void {
    const msg = this.messages[messageIndex];
    if (msg) {
      msg.thinkingExpanded = !msg.thinkingExpanded;
    }
  }

  toggleGlobalThinkingPreference(): void {
    this.defaultThinkingExpanded = !this.defaultThinkingExpanded;
    localStorage.setItem('core-thinking-expanded', String(this.defaultThinkingExpanded));

    // Apply to all existing messages
    this.messages.forEach(msg => {
      if (msg.sender === 'assistant' && msg.thinking) {
        msg.thinkingExpanded = this.defaultThinkingExpanded;
      }
    });
  }

  private pollForTitle(): void {
    if (!this.conversationId) {return;}

    // Poll for title every 2 seconds for up to 30 seconds
    let attempts = 0;
    const maxAttempts = 15;

    const interval = setInterval(() => {
      attempts++;

      this.http
        .get<{ id: string; title?: string }>(`${this._apiUrl}/conversations/${this.conversationId}`)
        .subscribe({
          next: (data) => {
            if (data.title && data.title !== 'New Conversation') {
              this.conversationTitle = data.title;
              this.isTitleGenerating = false;
              clearInterval(interval);
            } else if (attempts >= maxAttempts) {
              this.isTitleGenerating = false;
              clearInterval(interval);
            }
          },
          error: () => {
            this.isTitleGenerating = false;
            clearInterval(interval);
          }
        });
    }, 2000);
  }

  private scrollToBottom(): void {
    queueMicrotask(() => {
      if (this.scrollContainer) {
        this.scrollContainer.nativeElement.scrollTop = this.scrollContainer.nativeElement.scrollHeight;
      }
    });
  }
}
