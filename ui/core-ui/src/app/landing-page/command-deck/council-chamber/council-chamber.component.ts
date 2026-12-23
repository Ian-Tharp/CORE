import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';
import { CouncilSessionState } from '../cognition.store';

export interface CouncilSeat {
  readonly id: string;
  readonly label: string;
  readonly content: string;
  readonly confidencePct: number | null;
}

export interface CouncilVoteTally {
  readonly vote: string;
  readonly count: number;
}

/** Amphitheater projection of the live council session. */
@Component({
  selector: 'app-council-chamber',
  standalone: true,
  templateUrl: './council-chamber.component.html',
  styleUrl: './council-chamber.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush
})
export class CouncilChamberComponent {
  public readonly session = input<CouncilSessionState | null>(null);

  public readonly seats = computed<CouncilSeat[]>(() => {
    const session = this.session();
    if (!session) {
      return [];
    }
    const latest = new Map<string, CouncilSeat>();
    for (const perspective of session.perspectives) {
      const id = perspective.agentId || `voice-${latest.size + 1}`;
      latest.set(id, {
        id,
        label: id.replace(/^agent_/, ''),
        content: perspective.content?.trim() || 'Listening…',
        confidencePct:
          perspective.confidence === null ? null : Math.round(perspective.confidence * 100)
      });
    }
    return Array.from(latest.values());
  });

  public readonly tallies = computed<CouncilVoteTally[]>(() => {
    const session = this.session();
    if (!session) {
      return [];
    }
    const counts = new Map<string, number>();
    for (const vote of session.votes) {
      const key = (vote.vote || 'abstain').toLowerCase();
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return Array.from(counts.entries()).map(([vote, count]) => ({ vote, count }));
  });

  public readonly phaseLabel = computed(() => {
    const session = this.session();
    if (!session) {
      return 'Council idle';
    }
    if (session.complete) {
      return 'Session complete';
    }
    return session.phase.replace(/_/g, ' ');
  });
}
