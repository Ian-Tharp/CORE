import { ComponentFixture, TestBed } from '@angular/core/testing';

import { CouncilChamberComponent } from './council-chamber.component';
import { CouncilSessionState } from '../cognition.store';

const SESSION: CouncilSessionState = {
  sessionId: 'council-1',
  phase: 'synthesis_ready',
  round: 2,
  perspectives: [
    {
      agentId: 'core_c',
      content: 'The request is a reversible wording choice.',
      confidence: 0.82,
      roundNumber: 1,
      ts: '2026-12-19T20:00:00Z'
    },
    {
      agentId: 'devils_advocate',
      content: 'The tradeoff is still underspecified.',
      confidence: 0.61,
      roundNumber: 1,
      ts: '2026-12-19T20:00:01Z'
    }
  ],
  votes: [
    { agentId: 'core_c', vote: 'approve', confidence: 0.8, ts: '2026-12-19T20:00:02Z' },
    { agentId: 'devils_advocate', vote: 'revise', confidence: 0.6, ts: '2026-12-19T20:00:03Z' }
  ],
  synthesis: 'Keep the reversible path and record the dissent.',
  complete: false,
  ts: '2026-12-19T20:00:04Z'
};

describe('CouncilChamberComponent', () => {
  let fixture: ComponentFixture<CouncilChamberComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [CouncilChamberComponent]
    }).compileComponents();
    fixture = TestBed.createComponent(CouncilChamberComponent);
  });

  it('stays folded while no council session is active', () => {
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Council Chamber');
    expect(fixture.nativeElement.textContent).toContain('Council stays folded');
  });

  it('renders perspectives, vote tally, and synthesis for a live session', () => {
    fixture.componentRef.setInput('session', SESSION);
    fixture.detectChanges();

    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Round 2');
    expect(text).toContain('core_c');
    expect(text).toContain('underspecified');
    expect(text).toContain('approve · 1');
    expect(text).toContain('Keep the reversible path');
  });
});
