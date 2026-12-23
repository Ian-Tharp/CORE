import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { provideNoopAnimations } from '@angular/platform-browser/animations';
import { of, Subject, throwError } from 'rxjs';

import { EnginePlaygroundComponent } from './engine-playground.component';
import { COREStreamEvent, EngineService } from '../services/engine/engine.service';
import { COREState } from '../core/api.types';
import { heldEvent } from './approval-card.component.spec';

const at = '2026-01-01T00:00:00';
const done: COREStreamEvent = { event: 'complete', status: 'success', response: 'ok', timestamp: at };

describe('EnginePlaygroundComponent approvals', () => {
  let fixture: ComponentFixture<EnginePlaygroundComponent>;
  let component: EnginePlaygroundComponent;
  let el: HTMLElement;
  let runs: Subject<COREStreamEvent>[];
  let stream: jest.SpyInstance;
  let approve: jest.SpyInstance;

  beforeEach(() => {
    Object.defineProperty(globalThis.crypto, 'randomUUID', { value: () => 'run-1', configurable: true });
    TestBed.configureTestingModule({
      imports: [EnginePlaygroundComponent],
      providers: [provideHttpClient(), provideHttpClientTesting(), provideNoopAnimations()]
    });
    const engine = TestBed.inject(EngineService);
    runs = [];
    const next = () => { const s = new Subject<COREStreamEvent>(); runs.push(s); return s; };
    stream = jest.spyOn(engine, 'streamCoreExecution').mockImplementation(next);
    approve = jest.spyOn(engine, 'approveHeldSteps').mockImplementation(next);
    jest.spyOn(engine, 'getRunState').mockReturnValue(of());
    jest.spyOn(console, 'error').mockImplementation(() => undefined);

    fixture = TestBed.createComponent(EnginePlaygroundComponent);
    component = fixture.componentInstance;
    el = fixture.nativeElement;
    document.body.appendChild(el);
    component.inputText = 'save it';
    fixture.detectChanges();
  });
  afterEach(() => { el.remove(); jest.restoreAllMocks(); });

  const card = () => el.querySelector('app-approval-card');
  const status = () => el.querySelector<HTMLElement>('.approval-status')!;
  const click = (label: string) => {
    Array.from(card()!.querySelectorAll('button')).find((b) => b.textContent!.includes(label))!.click();
    fixture.detectChanges();
  };
  function hold() {
    component.runFullCORE();
    runs[0].next(heldEvent());
    fixture.detectChanges();
    expect(card()).toBeNull(); // not before the run has ended
    runs[0].next(done);
    runs[0].complete();
    fixture.detectChanges();
  }

  it('asks, and does not approve by itself', () => {
    hold();
    expect(card()).not.toBeNull();
    expect(status().getAttribute('role')).toBe('status');
    expect(status().textContent).toContain('needs your approval');
    expect(approve).not.toHaveBeenCalled();
  });

  it('approves the held run with only the shown action ids and follows the new run', () => {
    hold();
    click('Approve');
    expect(approve.mock.calls).toEqual([['run-1', ['digest-1']]]);
    expect(card()).toBeNull();
    expect(document.activeElement).toBe(status());

    runs[1].next({ event: 'start', run_id: 'run-2', timestamp: at });
    runs[1].next(done);
    runs[1].complete();
    fixture.detectChanges();
    expect(component.coreRunId).toBe('run-2');
    expect(status().textContent).toContain('has finished');
    expect(card()).toBeNull();
  });

  it('does not carry an approval over to the next request', () => {
    hold();
    click('Approve');
    runs[1].complete();
    component.runFullCORE();
    expect(stream.mock.calls[1]).toEqual(['run-1', 'save it']);
    runs[2].next(heldEvent());
    runs[2].complete();
    fixture.detectChanges();
    expect(card()).not.toBeNull();
    expect(approve).toHaveBeenCalledTimes(1);
  });

  it('declining sends nothing', () => {
    hold();
    click('Decline');
    expect(card()).toBeNull();
    expect(approve).not.toHaveBeenCalled();
    expect(status().textContent).toContain('did not run');
    expect(document.activeElement).toBe(status());
  });

  it('says so when the approved run fails', () => {
    hold();
    click('Approve');
    runs[1].error(new Error('HTTP 409: This approval was already used.'));
    fixture.detectChanges();
    expect(status().textContent).toContain('did not finish: HTTP 409');
    expect(component.coreRunning).toBe(false);
  });

  it('says so when an approved step fails', () => {
    hold();
    click('Approve');
    runs[1].next({
      event: 'step_executed', step_id: 's1', status: 'failure', outputs: {}, artifacts: [], logs: [],
      error: 'disk full', duration_seconds: 0, timestamp: at
    });
    runs[1].next(done);
    runs[1].complete();
    fixture.detectChanges();
    expect(status().textContent).toContain('a step failed');
  });

  it('clear removes the card', () => {
    hold();
    component.clear();
    fixture.detectChanges();
    expect(card()).toBeNull();
    expect(status().textContent).toBe('');
  });
});

describe('EnginePlaygroundComponent', () => {
  let component: EnginePlaygroundComponent;
  let fixture: ComponentFixture<EnginePlaygroundComponent>;
  const engineMock = {
    grantHitl: jest.fn().mockReturnValue(of({ run_id: 'run-1', hitl_grants: ['hold-1'] })),
    resumeRun: jest.fn().mockReturnValue(of({ run_id: 'run-1', loop: 'Phase: conversation', response: 'resumed' })),
    pauseRun: jest.fn().mockReturnValue(of({ run_id: 'run-1', paused: true, loop: 'Paused' })),
    abortRun: jest.fn().mockReturnValue(of({ run_id: 'run-1', aborted: true, loop: 'Aborted' })),
    steerRun: jest.fn().mockReturnValue(of({ run_id: 'run-1', steer_notes: ['slow down'] })),
    getRunState: jest.fn(),
    streamCoreExecution: jest.fn(),
    comprehensionStream: jest.fn(),
    orchestrationStream: jest.fn(),
    reasoningStream: jest.fn(),
    evaluationStream: jest.fn()
  };

  beforeEach(async () => {
    engineMock.grantHitl.mockClear();
    engineMock.resumeRun.mockClear();
    engineMock.pauseRun.mockClear();
    engineMock.abortRun.mockClear();
    engineMock.steerRun.mockClear();
    engineMock.getRunState.mockClear();
    engineMock.grantHitl.mockReturnValue(of({ run_id: 'run-1', hitl_grants: ['hold-1'] }));
    engineMock.resumeRun.mockReturnValue(of({ run_id: 'run-1', loop: 'Phase: conversation', response: 'resumed' }));
    engineMock.pauseRun.mockReturnValue(of({ run_id: 'run-1', paused: true, loop: 'Paused' }));
    engineMock.abortRun.mockReturnValue(of({ run_id: 'run-1', aborted: true, loop: 'Aborted' }));
    engineMock.steerRun.mockReturnValue(of({ run_id: 'run-1', steer_notes: ['slow down'] }));
    engineMock.streamCoreExecution.mockReturnValue(of({ event: 'complete', timestamp: '2026-12-19T20:00:00Z' }));
    engineMock.comprehensionStream.mockReturnValue(of({ type: 'chunk', text: 'ok' }));
    engineMock.orchestrationStream.mockReturnValue(of({ type: 'chunk', text: 'ok' }));
    engineMock.reasoningStream.mockReturnValue(of({ type: 'chunk', text: 'ok' }));
    engineMock.evaluationStream.mockReturnValue(of({ type: 'chunk', text: 'ok' }));
    engineMock.getRunState.mockReturnValue(
      of({
        run_id: 'run-1',
        user_input: 'write',
        step_results: [],
        current_node: 'conversation',
        execution_history: [],
        errors: [],
        warnings: [],
        started_at: '2026-12-19T20:00:00Z',
        loop: 'Phase: conversation'
      } as COREState)
    );
    await TestBed.configureTestingModule({
      imports: [EnginePlaygroundComponent],
      providers: [
        provideHttpClient(),
        provideHttpClientTesting(),
        provideNoopAnimations(),
        { provide: EngineService, useValue: engineMock }
      ]
    }).compileComponents();

    fixture = TestBed.createComponent(EnginePlaygroundComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('collects held HITL step ids from the run state', () => {
    component.coreState = {
      run_id: 'run-1',
      user_input: 'write',
      step_results: [
        {
          step_id: 'hold-1',
          status: 'failure',
          outputs: {},
          artifacts: [],
          logs: [],
          error: 'awaiting_hitl',
          attempt: 1,
          duration_seconds: 0
        }
      ],
      current_node: 'evaluation',
      execution_history: [],
      errors: [],
      warnings: [],
      started_at: '2026-12-19T20:00:00Z'
    };
    expect(component.heldStepIds).toEqual(['hold-1']);
  });

  it('grants and resumes held playground steps', () => {
    component.coreRunId = 'run-1';
    component.coreState = {
      run_id: 'run-1',
      user_input: 'write',
      step_results: [
        {
          step_id: 'hold-1',
          status: 'failure',
          outputs: {},
          artifacts: [],
          logs: [],
          error: 'awaiting_hitl',
          attempt: 1,
          duration_seconds: 0
        }
      ],
      current_node: 'evaluation',
      execution_history: [],
      errors: [],
      warnings: [],
      started_at: '2026-12-19T20:00:00Z'
    };

    component.approveHeldSteps();

    expect(engineMock.grantHitl).toHaveBeenCalledWith('run-1', ['hold-1']);
    expect(engineMock.resumeRun).toHaveBeenCalledWith('run-1');
    expect(engineMock.getRunState).toHaveBeenCalledWith('run-1');
  });

  it('pauses, steers, and aborts the active playground run', () => {
    component.coreRunId = 'run-1';
    component.pauseActiveRun();
    expect(engineMock.pauseRun).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Paused');

    component.steerText = 'slow down';
    component.steerActiveRun();
    expect(engineMock.steerRun).toHaveBeenCalledWith('run-1', 'slow down');

    component.abortActiveRun();
    expect(engineMock.abortRun).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Aborted');
  });

  it('resumes a paused playground run', () => {
    component.coreRunId = 'run-1';
    component.loopSentence = 'Paused';

    component.resumeActiveRun();

    expect(engineMock.resumeRun).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Phase: conversation');
    expect(engineMock.getRunState).toHaveBeenCalledWith('run-1');
  });

  it('surfaces an honest sentence when playground approval fails', () => {
    component.coreRunId = 'run-1';
    component.coreState = {
      run_id: 'run-1',
      user_input: 'write',
      step_results: [
        {
          step_id: 'hold-1',
          status: 'failure',
          outputs: {},
          artifacts: [],
          logs: [],
          error: 'awaiting_hitl',
          attempt: 1,
          duration_seconds: 0
        }
      ],
      current_node: 'evaluation',
      execution_history: [],
      errors: [],
      warnings: [],
      started_at: '2026-12-19T20:00:00Z'
    };
    component.loopSentence = 'Waiting: approve hold-1';
    engineMock.grantHitl.mockReturnValue(throwError(() => new Error('grant failed')));

    component.approveHeldSteps();

    expect(engineMock.grantHitl).toHaveBeenCalledWith('run-1', ['hold-1']);
    expect(engineMock.resumeRun).not.toHaveBeenCalled();
    expect(component.loopSentence).toBe('Could not approve the held playground steps.');
  });

  it('surfaces an honest sentence when the playground stream fails', () => {
    component.inputText = 'write a plan';
    engineMock.streamCoreExecution.mockReturnValue(throwError(() => new Error('stream failed')));
    Object.defineProperty(crypto, 'randomUUID', {
      configurable: true,
      value: () => 'run-fail'
    });

    component.runFullCORE();

    expect(engineMock.streamCoreExecution).toHaveBeenCalled();
    expect(component.loopSentence).toBe('Could not continue the playground run.');
    expect(component.coreRunning).toBe(false);
    expect(component.currentCoreNode).toBe('ERROR');
  });

  it('surfaces an honest sentence when playground run-state refresh fails', () => {
    component.coreRunId = 'run-1';
    component.loopSentence = 'Paused';
    engineMock.getRunState.mockReturnValue(throwError(() => new Error('missing run')));

    component.resumeActiveRun();

    expect(engineMock.getRunState).toHaveBeenCalledWith('run-1');
    expect(component.loopSentence).toBe('Could not refresh the playground run.');
  });

  it('surfaces an honest sentence when playground loop keys fail', () => {
    component.coreRunId = 'run-1';
    component.loopSentence = 'Paused';
    component.steerText = 'slow down';
    engineMock.pauseRun.mockReturnValue(throwError(() => new Error('pause failed')));
    engineMock.resumeRun.mockReturnValue(throwError(() => new Error('resume failed')));
    engineMock.abortRun.mockReturnValue(throwError(() => new Error('abort failed')));
    engineMock.steerRun.mockReturnValue(throwError(() => new Error('steer failed')));

    component.pauseActiveRun();
    expect(component.loopSentence).toBe('Could not pause the playground run.');

    component.loopSentence = 'Paused';
    component.resumeActiveRun();
    expect(component.loopSentence).toBe('Could not resume the playground run.');
    expect(component.runPaused).toBe(true);
    fixture.detectChanges();
    expect(
      (fixture.nativeElement as HTMLElement).querySelector('[aria-label="Resume the playground run"]')
    ).toBeTruthy();

    component.steerActiveRun();
    expect(component.loopSentence).toBe('Could not steer the playground run.');

    component.abortActiveRun();
    expect(component.loopSentence).toBe('Could not abort the playground run.');
    expect(component.runPaused).toBe(true);
  });

  it('surfaces an honest sentence when a playground stage stream fails', () => {
    component.inputText = 'write a plan';
    engineMock.comprehensionStream.mockReturnValue(throwError(() => new Error('stage failed')));
    Object.defineProperty(crypto, 'randomUUID', {
      configurable: true,
      value: () => 'run-stage-fail'
    });

    component.runComprehension();

    expect(engineMock.comprehensionStream).toHaveBeenCalled();
    expect(component.loopSentence).toBe('Could not continue the playground comprehension step.');
    expect(component.stepBusy['Comprehension']).toBe(false);
    expect(component.activeStepIndex).toBe(0);
  });
});
