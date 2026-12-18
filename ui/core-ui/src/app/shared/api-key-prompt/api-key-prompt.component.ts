import { Component, ElementRef, effect, inject, viewChild } from '@angular/core';
import { AppConfigService } from '../../services/config/app-config.service';

/** Asks for the backend's API key when a request was refused for lack of a valid one. */
@Component({
  selector: 'app-api-key-prompt',
  template: `
    <dialog #dialog aria-labelledby="api-key-title" aria-describedby="api-key-help">
      <form (submit)="save($event, key.value)">
        <h2 id="api-key-title">CORE needs its API key</h2>
        <p id="api-key-help">
          {{ config.apiKey ? 'The backend refused the saved key.' : 'This browser has no key yet.' }}
          Copy the value of <code>CORE_API_KEY</code> from <code>backend/.env</code> on the machine
          that runs CORE. This browser will remember it.
        </p>
        <label for="api-key-input">API key</label>
        <input #key id="api-key-input" type="password" autocomplete="off" spellcheck="false" required
               pattern="\\s*[!-~]+\\s*" title="Letters, digits and symbols, without spaces" />
        <div class="actions">
          <button type="submit" class="sp-btn-gradient-primary">Save and reload</button>
          <button type="button" class="sp-btn-gradient-secondary" (click)="dialog.close()">Not now</button>
        </div>
      </form>
    </dialog>
  `,
  styleUrl: './api-key-prompt.component.scss'
})
export class ApiKeyPromptComponent {
  protected readonly config = inject(AppConfigService);
  private readonly _dialog = viewChild.required<ElementRef<HTMLDialogElement>>('dialog');

  constructor() {
    effect(() => {
      const dialog = this._dialog().nativeElement;
      if (this.config.apiKeyRejected() && !dialog.open) { dialog.showModal(); }
    });
  }

  protected save(event: Event, key: string): void {
    event.preventDefault();
    this.config.saveApiKey(key);
    this.reload();
  }

  /** Every service starts over with the new key. */
  protected reload(): void { window.location.reload(); }
}
