import {
  AgentActivityEvent,
  TaskProgressEvent
} from './cognition.store';
import {
  CognitionStage,
  StageId,
  StageState
} from './cognition-graph/cognition-graph.component';

const STAGE_IDS: readonly StageId[] = [
  'comprehension',
  'orchestration',
  'reasoning',
  'evaluation'
];

const STAGE_LABELS: Record<StageId, string> = {
  comprehension: 'Comprehension',
  orchestration: 'Orchestration',
  reasoning: 'Reasoning',
  evaluation: 'Evaluation'
};

interface StageEvidence {
  readonly ts: string;
  readonly state: StageState;
  readonly agent?: { id: string; label: string };
}

/** Map free text onto a C-O-R-E stage. Conversation is intentionally unmapped. */
export function stageFromText(raw: string): StageId | null {
  const text = raw.toLowerCase();
  if (text.includes('comprehension')) {
    return 'comprehension';
  }
  if (text.includes('orchestration')) {
    return 'orchestration';
  }
  if (text.includes('reasoning')) {
    return 'reasoning';
  }
  if (text.includes('evaluation')) {
    return 'evaluation';
  }
  return null;
}

/** Prefer graph metadata.node, then agent id / action / message. */
export function stageForAgent(agent: AgentActivityEvent): StageId | null {
  const node = agent.metadata?.['node'];
  if (typeof node === 'string') {
    return stageFromText(node);
  }
  return stageFromText(`${agent.agent_id} ${agent.action} ${agent.message ?? ''}`);
}

/** Prefer `current_step` so TaskStage values like `queued` cannot remap a node. */
export function stageForTask(task: TaskProgressEvent): StageId | null {
  const step = (task.current_step ?? '').trim();
  if (step) {
    return stageFromText(step);
  }
  return stageFromText(task.message ?? '');
}

export function stateForAgent(agent: AgentActivityEvent): StageState {
  switch (agent.status) {
    case 'thinking':
    case 'waiting':
      return 'thinking';
    case 'active':
    case 'executing':
      return 'executing';
    case 'complete':
      return 'complete';
    case 'error':
      return 'error';
    default:
      return 'idle';
  }
}

export function stateForTask(task: TaskProgressEvent, stage: StageId): StageState {
  if (task.stage === 'failed' || task.stage === 'cancelled') {
    return 'error';
  }
  if (taskLooksComplete(task)) {
    return 'complete';
  }
  return stage === 'reasoning' ? 'executing' : 'thinking';
}

/** Project latest cognition frames onto the four pipeline nodes. */
export function buildPipelineStages(
  agents: readonly AgentActivityEvent[],
  tasks: readonly TaskProgressEvent[]
): CognitionStage[] {
  const latest: Record<StageId, StageEvidence | null> = {
    comprehension: null,
    orchestration: null,
    reasoning: null,
    evaluation: null
  };
  const attached: Record<StageId, { id: string; label: string }[]> = {
    comprehension: [],
    orchestration: [],
    reasoning: [],
    evaluation: []
  };

  for (const task of tasks) {
    if (isConversationTask(task)) {
      continue;
    }
    const stage = stageForTask(task);
    if (!stage) {
      continue;
    }
    latest[stage] = newer(latest[stage], {
      ts: task.timestamp,
      state: stateForTask(task, stage)
    });
  }

  for (const agent of agents) {
    const stage = stageForAgent(agent);
    if (!stage) {
      continue;
    }
    attached[stage].push({
      id: agent.agent_id,
      label: agent.agent_id.replace(/^agent_/, '')
    });
    latest[stage] = newer(latest[stage], {
      ts: agent.timestamp,
      state: stateForAgent(agent),
      agent: {
        id: agent.agent_id,
        label: agent.agent_id.replace(/^agent_/, '')
      }
    });
  }

  return STAGE_IDS.map((id) => ({
    id,
    label: STAGE_LABELS[id],
    state: latest[id]?.state ?? 'idle',
    agents: attached[id]
  }));
}

function isConversationTask(task: TaskProgressEvent): boolean {
  const step = (task.current_step ?? '').toLowerCase();
  return step.includes('conversation');
}

function taskLooksComplete(task: TaskProgressEvent): boolean {
  if (task.stage === 'complete') {
    return true;
  }
  const message = (task.message ?? '').toLowerCase();
  return message.includes('complete') || message.includes('✓') || message.includes('got it');
}

function newer(current: StageEvidence | null, next: StageEvidence): StageEvidence {
  if (!current) {
    return next;
  }
  if (next.ts > current.ts) {
    return next;
  }
  if (next.ts < current.ts) {
    return current;
  }
  return next;
}
