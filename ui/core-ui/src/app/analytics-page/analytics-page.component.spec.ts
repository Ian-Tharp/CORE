import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';

import { AnalyticsPageComponent } from './analytics-page.component';

describe('AnalyticsPageComponent', () => {
  let fixture: ComponentFixture<AnalyticsPageComponent>;
  let httpMock: HttpTestingController;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [AnalyticsPageComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()]
    }).compileComponents();

    fixture = TestBed.createComponent(AnalyticsPageComponent);
    httpMock = TestBed.inject(HttpTestingController);
    fixture.detectChanges();
  });

  afterEach(() => {
    httpMock.verify();
  });

  it('should create', () => {
    httpMock.expectOne('http://localhost:8001/cognition/analytics').flush({
      source: 'live',
      kpis: [],
      throughput: [],
      insights: []
    });
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('renders live KPI values from the cognition analytics feed', () => {
    httpMock.expectOne('http://localhost:8001/cognition/analytics').flush({
      source: 'live',
      kpis: [
        { id: 'council', label: 'Council Sessions', value: 3, icon: 'groups', accent: 'teal', trend: 0 }
      ],
      throughput: [0, 1, 2],
      insights: [{ id: 'council', icon: 'groups', text: '3 council session(s) are on record.', tone: 'info' }]
    });
    fixture.detectChanges();

    const text = fixture.nativeElement.textContent as string;
    expect(text).toContain('Live · cognition telemetry');
    expect(text).toContain('Council Sessions');
    expect(text).toContain('3 council session(s) are on record.');
    expect(text).not.toContain('Preview · sample telemetry');
  });
});
