import { ComponentFixture, TestBed } from '@angular/core/testing';

import { CommandPaletteComponent } from './command-palette.component';

describe('CommandPaletteComponent', () => {
  let fixture: ComponentFixture<CommandPaletteComponent>;
  let component: CommandPaletteComponent;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [CommandPaletteComponent]
    }).compileComponents();
    fixture = TestBed.createComponent(CommandPaletteComponent);
    component = fixture.componentInstance;
  });

  it('stays closed until opened', () => {
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).not.toContain('Steer the deck');
  });

  it('filters commands and emits the chosen action', () => {
    const chosen: string[] = [];
    component.chosen.subscribe((id) => chosen.push(id));
    fixture.componentRef.setInput('open', true);
    fixture.componentRef.setInput('actions', [
      { id: 'pause', label: 'Pause the current run', hint: 'Loop key' },
      { id: 'abort', label: 'Abort the current run', hint: 'Loop key' }
    ]);
    fixture.detectChanges();

    component.onQuery('abort');
    fixture.detectChanges();
    expect(fixture.nativeElement.textContent).toContain('Abort the current run');
    expect(fixture.nativeElement.textContent).not.toContain('Pause the current run');

    component.choose('abort');
    expect(chosen).toEqual(['abort']);
  });
});
