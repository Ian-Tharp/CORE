import { Component, EventEmitter, Input, Output, ChangeDetectionStrategy } from '@angular/core';
import { MatButtonModule } from '@angular/material/button';
import { MatIconModule } from '@angular/material/icon';
import { ConfirmationRequiredEvent, HeldStep } from '../services/engine/engine.service';

// Characters that draw nothing or reorder text (control, zero-width, bidi).
// The model wrote these values, and they must not make a path look like another.
const HIDDEN = /(?![\n\t])[\p{Cc}\p{Cf}\u2028\u2029]/gu;

/** Text the model wrote, with hidden characters made visible as \uXXXX. */
export function visibleText(value: unknown): string {
  const text = typeof value === 'string' ? value : JSON.stringify(value, null, 2) ?? '';
  return text
    .replace(/\r\n/g, '\n')
    .replace(HIDDEN, (c) => `\\u${c.codePointAt(0)!.toString(16).padStart(4, '0')}`);
}

/**
 * Asks the user to approve or decline steps the engine held.
 * Shows the full params, because approving runs exactly those.
 */
@Component({
  selector: 'app-approval-card',
  standalone: true,
  imports: [MatButtonModule, MatIconModule],
  templateUrl: './approval-card.component.html',
  changeDetection: ChangeDetectionStrategy.Eager,
  styleUrls: ['./approval-card.component.scss']
})
export class ApprovalCardComponent {
  @Input({ required: true }) request!: ConfirmationRequiredEvent;
  /** The action ids of the steps that were shown. */
  @Output() readonly approve = new EventEmitter<string[]>();
  @Output() readonly decline = new EventEmitter<void>();

  public readonly text = visibleText;

  public params(step: HeldStep): Array<{ key: string; value: string; lines: number; long: boolean }> {
    return Object.entries(step.params).map(([key, raw]) => {
      const value = visibleText(raw);
      const lines = value.split('\n').length;
      return { key: visibleText(key), value, lines, long: value.length > 300 || lines > 8 };
    });
  }

  public onApprove(): void {
    this.approve.emit(this.request.steps.map((s) => s.action_id));
  }
}
