import { ChangeDetectionStrategy, Component, computed, input, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';

export interface CommandPaletteAction {
  readonly id: string;
  readonly label: string;
  readonly hint: string;
}

/** Keyboard-first steer surface for command-deck loop keys. */
@Component({
  selector: 'app-command-palette',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './command-palette.component.html',
  styleUrl: './command-palette.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush
})
export class CommandPaletteComponent {
  public readonly open = input<boolean>(false);
  public readonly actions = input<readonly CommandPaletteAction[]>([]);
  public readonly closed = output<void>();
  public readonly chosen = output<string>();

  public readonly query = signal('');

  public readonly filtered = computed(() => {
    const needle = this.query().trim().toLowerCase();
    const actions = this.actions();
    if (!needle) {
      return actions;
    }
    return actions.filter((action) =>
      `${action.label} ${action.hint}`.toLowerCase().includes(needle)
    );
  });

  public onQuery(value: string): void {
    this.query.set(value);
  }

  public choose(id: string): void {
    this.chosen.emit(id);
    this.query.set('');
  }

  public dismiss(): void {
    this.query.set('');
    this.closed.emit();
  }
}
