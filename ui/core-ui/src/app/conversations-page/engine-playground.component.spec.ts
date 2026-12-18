import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { provideNoopAnimations } from '@angular/platform-browser/animations';
import { of, Subject } from 'rxjs';

import { EnginePlaygroundComponent } from './engine-playground.component';
import { COREStreamEvent, EngineService } from '../services/engine/engine.service';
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
