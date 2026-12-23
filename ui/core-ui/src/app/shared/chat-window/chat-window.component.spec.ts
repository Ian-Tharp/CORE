import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { provideNoopAnimations } from '@angular/platform-browser/animations';
import { of, throwError } from 'rxjs';

import { ChatWindowComponent } from './chat-window.component';
import { ChatService } from '../../services/chat/chat-service';
import { EngineService } from '../../services/engine/engine.service';
import { KnowledgebaseService } from '../../services/knowledgebase/knowledgebase.service';

describe('ChatWindowComponent', () => {
  let component: ChatWindowComponent;
  let fixture: ComponentFixture<ChatWindowComponent>;

  const chatServiceMock = {
    sendMessage: jest.fn().mockReturnValue(of('')),
    clearMessages: jest.fn(),
    addMessage: jest.fn()
  };

  const kbServiceMock = {
    // Component subscribes to files$ in its constructor.
    files$: of([])
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      // ChatWindowComponent is standalone -> import it, do not declare it.
      imports: [ChatWindowComponent],
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        provideNoopAnimations(),
        { provide: ChatService, useValue: chatServiceMock },
        { provide: KnowledgebaseService, useValue: kbServiceMock }
      ]
    }).compileComponents();

    fixture = TestBed.createComponent(ChatWindowComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });

  it('keeps in-flight messages when the conversation id arrives mid-turn', () => {
    component.isStreaming = true;
    component.messages = [
      { sender: 'user', text: 'hello loop', thinking: '', thinkingExpanded: false }
    ];
    component.ngOnChanges({
      conversationId: {
        previousValue: undefined,
        currentValue: 'conv-1',
        firstChange: false,
        isFirstChange: () => false
      }
    });
    expect(component.messages).toEqual([
      { sender: 'user', text: 'hello loop', thinking: '', thinkingExpanded: false }
    ]);
    expect(chatServiceMock.clearMessages).not.toHaveBeenCalled();
  });

  it('toggles Cognitive loop from the header button click', () => {
    expect(component.useCognitiveLoop).toBe(false);
    const compiled = fixture.nativeElement as HTMLElement;
    const toggle = compiled.querySelector('button.loop-toggle') as HTMLButtonElement;
    toggle.click();
    fixture.detectChanges();
    expect(component.useCognitiveLoop).toBe(true);
    expect(toggle.getAttribute('aria-pressed')).toBe('true');
    expect(toggle.textContent).toContain('Cognitive loop');
  });

  it('keeps Council folded and opted out until the user opens it', () => {
    expect(component.councilOpen).toBe(false);
    expect(component.councilOptIn).toBe(false);
    component.useCognitiveLoop = true;
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.textContent).toContain('Council');
    expect(compiled.textContent).not.toContain('Opt in to Council');
    component.councilOpen = true;
    fixture.detectChanges();
    expect(compiled.textContent).toContain('Opt in to Council');
  });

  it('reads held HITL steps from the structured result field', () => {
    expect(
      component.heldStepsFromPayload(
        { held_step_ids: ['hold-1', 'hold-2'] },
        'I paused before a step that needs your approval: other.'
      )
    ).toEqual(['hold-1', 'hold-2']);
  });

  it('shows pause and resume loop keys while a cognitive-loop run is paused', () => {
    component.useCognitiveLoop = true;
    component.loopSentence = 'Paused';
    fixture.detectChanges();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('[aria-label="Pause the current run"]')).toBeTruthy();
    expect(compiled.querySelector('[aria-label="Resume the current run"]')).toBeTruthy();
  });

  it('resumes a paused cognitive-loop run', () => {
    component.useCognitiveLoop = true;
    component.activeRunId = 'run-1';
    component.loopSentence = 'Paused';
    component.messages = [
      { sender: 'assistant', text: '', thinking: '', thinkingExpanded: false }
    ];
    const engine = TestBed.inject(EngineService);
    jest.spyOn(engine, 'resumeRun').mockReturnValue(
      of({ run_id: 'run-1', loop: 'Phase: conversation', response: 'continued' })
    );

    component.resumeActiveRun();

    expect(engine.resumeRun).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Phase: conversation');
    expect(component.messages[0].text).toBe('continued');
  });

  it('surfaces an honest sentence when approving held steps fails', () => {
    component.useCognitiveLoop = true;
    component.activeRunId = 'run-1';
    component.heldStepIds = ['hold-1'];
    component.loopSentence = 'Waiting: approve hold-1';
    const engine = TestBed.inject(EngineService);
    jest.spyOn(engine, 'grantHitl').mockReturnValue(throwError(() => new Error('grant failed')));

    component.approveHeldSteps();

    expect(engine.grantHitl).toHaveBeenCalledWith('run-1', ['hold-1']);
    expect(component.loopSentence).toBe('Could not approve the held steps.');
    expect(component.heldStepIds).toEqual(['hold-1']);
  });

  it('surfaces an honest sentence when resume after approval fails', () => {
    component.useCognitiveLoop = true;
    component.activeRunId = 'run-1';
    component.heldStepIds = ['hold-1'];
    component.loopSentence = 'Waiting: approve hold-1';
    const engine = TestBed.inject(EngineService);
    jest.spyOn(engine, 'grantHitl').mockReturnValue(of({ run_id: 'run-1', hitl_grants: ['hold-1'] }));
    jest.spyOn(engine, 'resumeRun').mockReturnValue(throwError(() => new Error('resume failed')));

    component.approveHeldSteps();

    expect(engine.resumeRun).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Could not resume the approved run.');
    expect(component.heldStepIds).toEqual(['hold-1']);
  });

  it('surfaces an honest sentence when loop keys fail', () => {
    component.useCognitiveLoop = true;
    component.activeRunId = 'run-1';
    component.loopSentence = 'Paused';
    component.steerText = 'slow down';
    const engine = TestBed.inject(EngineService);
    jest.spyOn(engine, 'pauseRun').mockReturnValue(throwError(() => new Error('pause failed')));
    jest.spyOn(engine, 'resumeRun').mockReturnValue(throwError(() => new Error('resume failed')));
    jest.spyOn(engine, 'abortRun').mockReturnValue(throwError(() => new Error('abort failed')));
    jest.spyOn(engine, 'steerRun').mockReturnValue(throwError(() => new Error('steer failed')));

    component.pauseActiveRun();
    expect(component.loopSentence).toBe('Could not pause the current run.');

    component.loopSentence = 'Paused';
    component.resumeActiveRun();
    expect(component.loopSentence).toBe('Could not resume the current run.');
    expect(component.runPaused).toBe(true);
    fixture.detectChanges();
    expect(
      (fixture.nativeElement as HTMLElement).querySelector('[aria-label="Resume the current run"]')
    ).toBeTruthy();

    component.steerActiveRun();
    expect(component.loopSentence).toBe('Could not steer the current run.');

    component.abortActiveRun();
    expect(component.loopSentence).toBe('Could not abort the current run.');
    expect(component.runPaused).toBe(true);
  });

  it('surfaces an honest sentence when the cognitive loop stream fails', () => {
    component.useCognitiveLoop = true;
    component.conversationId = 'conv-1';
    component.newMessage = 'hello loop';
    const engine = TestBed.inject(EngineService);
    jest.spyOn(engine, 'streamCoreRun').mockReturnValue(throwError(() => 'HTTP 503: unavailable'));

    component.sendMessage();

    expect(engine.streamCoreRun).toHaveBeenCalled();
    expect(component.loopSentence).toBe('Could not continue the cognitive loop.');
    expect(component.messages[1].text).toBe('[error] HTTP 503: unavailable');
    expect(component.isStreaming).toBe(false);
  });

  it('surfaces an honest sentence when conversation create fails', () => {
    const http = TestBed.inject(HttpTestingController);
    const engine = TestBed.inject(EngineService);
    const streamSpy = jest.spyOn(engine, 'streamCoreRun');
    component.useCognitiveLoop = true;
    component.conversationId = undefined;
    component.newMessage = 'hello loop';

    component.sendMessage();
    const req = http.expectOne('http://localhost:8001/conversations/');
    req.flush({ detail: 'unavailable' }, { status: 503, statusText: 'Service Unavailable' });

    expect(component.loopSentence).toBe('Could not start a conversation.');
    expect(component.newMessage).toBe('hello loop');
    expect(component.messages).toEqual([]);
    expect(streamSpy).not.toHaveBeenCalled();
    expect(component.isStreaming).toBe(false);
  });

  it('falls back to the approval sentence when held_step_ids is absent', () => {
    expect(
      component.heldStepsFromPayload(
        {},
        'I paused before a step that needs your approval: hold-1, hold-2.'
      )
    ).toEqual(['hold-1', 'hold-2']);
  });
});
