import { ComponentFixture, TestBed } from '@angular/core/testing';

import { ApprovalCardComponent, visibleText } from './approval-card.component';
import { ConfirmationRequiredEvent, HeldStep } from '../services/engine/engine.service';

export function heldStep(over: Partial<HeldStep> = {}): HeldStep {
  return {
    step_id: 's1',
    step_name: 'Save config',
    description: 'Stores the settings',
    tool: 'file_operations',
    capability_id: 'file_operations.write',
    side_effect: 'write',
    reason: 'write',
    target: 'config.yaml',
    effect: 'Write or create a file in the workspace, replacing its contents',
    params: { action: 'write', path: 'config.yaml', content: 'a: 1' },
    action_id: 'digest-1',
    ...over
  };
}

export function heldEvent(steps = [heldStep()], waiting: string[] = []): ConfirmationRequiredEvent {
  return {
    event: 'confirmation_required', run_id: 'run-1', steps, waiting_steps: waiting,
    timestamp: '2026-01-01T00:00:00'
  };
}

describe('ApprovalCardComponent', () => {
  let fixture: ComponentFixture<ApprovalCardComponent>;
  let el: HTMLElement;

  function show(event: ConfirmationRequiredEvent) {
    fixture = TestBed.createComponent(ApprovalCardComponent);
    fixture.componentRef.setInput('request', event);
    fixture.detectChanges();
    el = fixture.nativeElement;
  }
  const button = (label: string) =>
    Array.from(el.querySelectorAll('button')).find((b) => b.textContent!.includes(label))!;

  it('shows the action, target, effect and full params', () => {
    const content = 'line\n'.repeat(500);
    show(heldEvent([heldStep({ params: { path: 'config.yaml', content } })], ['Read it back']));
    const text = el.textContent!;
    for (const part of ['Changes data', 'file_operations.write', 'config.yaml', 'replacing its contents', 'Read it back']) {
      expect(text).toContain(part);
    }
    expect(Array.from(el.querySelectorAll('pre')).map((p) => p.textContent)).toContain(content);
    expect(text).toContain('501 lines. Scroll to read all of it.');
    expect(text).toContain('Changes data: file_operations.write on config.yaml');
  });

  it('renders model text as plain text', () => {
    const html = '<img src=x onerror=alert(1)><b>bold</b>';
    show(heldEvent([heldStep({ step_name: html, description: html, target: html, params: { path: html } })]));
    expect(el.querySelector('img, b')).toBeNull();
    expect(el.textContent).toContain(html);
  });

  it('makes hidden and reordering characters visible', () => {
    expect(visibleText('a\u202etxt.exe')).toBe('a\\u202etxt.exe');
    expect(visibleText('x\u200by\u0000')).toBe('x\\u200by\\u0000');
    expect(visibleText('two\r\nlines\tok')).toBe('two\nlines\tok');
    expect(visibleText({ a: 1 })).toContain('"a": 1');
    show(heldEvent([heldStep({ target: 'a\u202etxt.exe', params: { path: 'a\u202etxt.exe' } })]));
    expect(el.textContent).not.toContain('\u202e');
  });

  it('emits only the shown action ids on approve, and nothing by itself', () => {
    show(heldEvent([heldStep(), heldStep({ step_id: 's2', action_id: 'digest-2' })]));
    const approved: string[][] = [];
    const declined = jest.fn();
    fixture.componentInstance.approve.subscribe((ids) => approved.push(ids));
    fixture.componentInstance.decline.subscribe(declined);
    expect(approved).toEqual([]);
    button('Approve 2 steps').click();
    expect(approved).toEqual([['digest-1', 'digest-2']]);
    button('Decline').click();
    expect(declined).toHaveBeenCalledTimes(1);
  });

  it('is labelled, and long values can be scrolled with the keyboard', () => {
    show(heldEvent([heldStep({ params: { path: 'short', content: 'x'.repeat(400) } })]));
    const section = el.querySelector('section')!;
    expect(el.querySelector('#' + section.getAttribute('aria-labelledby'))!.textContent).toContain('Approval needed');
    const [short, long] = Array.from(el.querySelectorAll('pre'));
    expect(short.hasAttribute('tabindex')).toBe(false);
    expect(long.getAttribute('tabindex')).toBe('0');
    expect(long.getAttribute('aria-label')).toContain('content');
  });
});
