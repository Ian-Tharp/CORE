import {
  AgentActivityEvent,
  TaskProgressEvent
} from './cognition.store';
import { buildPipelineStages, stageForTask } from './pipeline-stages';

function agent(
  id: string,
  status: AgentActivityEvent['status'],
  timestamp: string,
  overrides: Partial<AgentActivityEvent> = {}
): AgentActivityEvent {
  return {
    event_type: 'agent_activity',
    event_id: `evt-${id}-${timestamp}`,
    timestamp,
    agent_id: id,
    action: `${id.replace('-agent', '')}_${status}`,
    status,
    message: `${id} ${status}`,
    metadata: { node: id.replace('-agent', '') },
    ...overrides
  };
}

function task(
  currentStep: string,
  stage: TaskProgressEvent['stage'],
  timestamp: string,
  overrides: Partial<TaskProgressEvent> = {}
): TaskProgressEvent {
  return {
    event_type: 'task_progress',
    event_id: `task-${currentStep}-${timestamp}`,
    timestamp,
    task_id: 'run-1',
    progress_pct: 10,
    stage,
    message: `${currentStep} ${stage}`,
    current_step: currentStep,
    ...overrides
  };
}

describe('buildPipelineStages', () => {
  it('maps a finished conversation turn to comprehension complete and leaves O-R-E idle', () => {
    const stages = buildPipelineStages(
      [
        agent('comprehension-agent', 'complete', '2026-12-19T19:28:46.130500'),
        agent('conversation-agent', 'complete', '2026-12-19T19:28:59.926836')
      ],
      [
        task('conversation', 'complete', '2026-12-19T19:28:59.927353', {
          message: 'CORE cognitive turn complete',
          progress_pct: 100
        })
      ]
    );

    expect(stages.map((stage) => [stage.id, stage.state])).toEqual([
      ['comprehension', 'complete'],
      ['orchestration', 'idle'],
      ['reasoning', 'idle'],
      ['evaluation', 'idle']
    ]);
  });

  it('treats a named node complete frame as complete even when TaskStage stays queued', () => {
    const stages = buildPipelineStages(
      [agent('comprehension-agent', 'complete', '2026-12-19T19:28:46.130500')],
      [
        task('comprehension', 'queued', '2026-12-19T19:28:46.131004', {
          message: '✓ Got it!',
          progress_pct: 10
        })
      ]
    );

    expect(stages[0].state).toBe('complete');
  });

  it('keeps graph-node frames on the reasoning stage', () => {
    const stages = buildPipelineStages(
      [
        agent('reasoning-agent', 'thinking', '2026-12-19T20:01:00.000000'),
        agent('graph-n1', 'waiting', '2026-12-19T20:01:01.000000', {
          metadata: { node: 'reasoning', graph_node: 'n1', kind: 'wait_for_event' }
        })
      ],
      [task('reasoning', 'processing', '2026-12-19T20:01:01.000000')]
    );

    expect(stages.find((stage) => stage.id === 'reasoning')?.state).toBe('thinking');
    expect(stages.find((stage) => stage.id === 'evaluation')?.state).toBe('idle');
  });

  it('lets a newer thinking frame reopen a previously complete stage', () => {
    const stages = buildPipelineStages(
      [
        agent('comprehension-agent', 'thinking', '2026-12-19T20:00:00.000000', {
          action: 'comprehension_start',
          message: 'Understanding your request...'
        })
      ],
      [
        task('comprehension', 'queued', '2026-12-19T20:00:00.000000', {
          message: 'Understanding your request...',
          progress_pct: 2
        })
      ]
    );

    expect(stages[0].state).toBe('thinking');
  });

  it('does not light O-R-E from a conversation TaskStage complete frame', () => {
    const stages = buildPipelineStages(
      [],
      [
        task('conversation', 'complete', '2026-12-19T19:28:59.927353', {
          message: 'CORE cognitive turn complete'
        })
      ]
    );

    expect(stages.every((stage) => stage.state === 'idle')).toBe(true);
    expect(stageForTask(task('conversation', 'complete', '2026-12-19T19:28:59.927353'))).toBeNull();
  });

  it('shows evaluation as thinking while a HITL wait is open', () => {
    const stages = buildPipelineStages(
      [
        agent('evaluation-agent', 'waiting', '2026-12-19T20:01:00.000000', {
          action: 'evaluation_waiting',
          message: 'Waiting for a grant'
        })
      ],
      []
    );

    expect(stages[3].state).toBe('thinking');
  });
});
