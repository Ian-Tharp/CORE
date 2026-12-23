import { HttpClient } from '@angular/common/http';
import { ChangeDetectionStrategy, Component, OnInit, computed, inject, signal } from '@angular/core';
import { MatIconModule } from '@angular/material/icon';
import { AppConfigService } from '../services/config/app-config.service';
import { CountUpDirective } from '../shared/directives/count-up.directive';

/** A headline cognition metric rendered as a KPI card. */
interface AnalyticKpi {
  readonly id: string;
  readonly label: string;
  readonly value: number;
  readonly unit?: string;
  readonly icon: string;
  readonly accent: 'energy' | 'amber' | 'teal' | 'success';
  /** Percent change vs. the previous window (signed). */
  readonly trend: number;
}

/** A single derived-insight row. */
interface InsightRow {
  readonly id: string;
  readonly icon: string;
  readonly text: string;
  readonly tone: 'info' | 'positive' | 'warning';
}

interface AnalyticsPayload {
  readonly source: string;
  readonly kpis: readonly AnalyticKpi[];
  readonly throughput: readonly number[];
  readonly insights: readonly InsightRow[];
}

/**
 * Analytics surface — a cognition-telemetry dashboard styled to match the
 * command deck. Values come from `GET /cognition/analytics`.
 */
@Component({
  selector: 'app-analytics-page',
  standalone: true,
  imports: [MatIconModule, CountUpDirective],
  templateUrl: './analytics-page.component.html',
  styleUrl: './analytics-page.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush
})
export class AnalyticsPageComponent implements OnInit {
  private readonly _http = inject(HttpClient);
  private readonly _config = inject(AppConfigService);

  public readonly live = signal(false);
  public readonly kpis = signal<readonly AnalyticKpi[]>([]);
  public readonly throughput = signal<readonly number[]>(Array.from({ length: 24 }, () => 0));
  public readonly insights = signal<readonly InsightRow[]>([]);

  /** Series maximum, floored at 1 to avoid divide-by-zero. */
  public readonly throughputMax = computed<number>(() => Math.max(1, ...this.throughput()));

  public readonly trackKpi = (_: number, k: AnalyticKpi): string => k.id;
  public readonly trackInsight = (_: number, r: InsightRow): string => r.id;

  public ngOnInit(): void {
    this._http.get<AnalyticsPayload>(`${this._config.apiBaseUrl}/cognition/analytics`).subscribe({
      next: (payload) => {
        this.kpis.set(payload.kpis ?? []);
        this.throughput.set(payload.throughput?.length ? payload.throughput : this.throughput());
        this.insights.set(payload.insights ?? []);
        this.live.set(payload.source === 'live');
      },
      error: () => {
        this.live.set(false);
        this.insights.set([
          {
            id: 'offline',
            icon: 'cloud_off',
            text: 'Analytics feed is unavailable.',
            tone: 'warning'
          }
        ]);
      }
    });
  }

  /** Bar height (0-100%) normalized against the series maximum. */
  public barHeight(value: number): number {
    return Math.round((value / this.throughputMax()) * 100);
  }
}
