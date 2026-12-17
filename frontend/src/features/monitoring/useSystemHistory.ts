import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";

export interface SystemSample {
  t: string;
  cpu: number;
  ram: number;
  disk: number;
  [gpuKey: string]: number | string;
}

const MAX_POINTS = 60;

/** Polls /monitoring/system and /monitoring/gpu every `intervalMs` and keeps a rolling history. */
export function useSystemHistory(intervalMs = 3000) {
  const system = useQuery({ queryKey: qk.system, queryFn: api.monitoring.system, refetchInterval: intervalMs });
  const gpu = useQuery({ queryKey: qk.gpu, queryFn: api.monitoring.gpu, refetchInterval: intervalMs });
  const [history, setHistory] = useState<SystemSample[]>([]);
  const lastTs = useRef<string | null>(null);

  useEffect(() => {
    const s = system.data;
    if (!s || s.timestamp === lastTs.current) return;
    lastTs.current = s.timestamp;
    const sample: SystemSample = {
      t: new Date(s.timestamp).toLocaleTimeString(),
      cpu: s.cpu_percent,
      ram: s.memory.percent,
      disk: s.disk.percent,
    };
    for (const g of gpu.data?.gpus ?? []) {
      sample[`gpu${g.index}@${g.worker}_util`] = g.utilization_percent ?? 0;
      sample[`gpu${g.index}@${g.worker}_vram`] = g.memory_total_mb ? (100 * g.memory_used_mb) / g.memory_total_mb : 0;
    }
    setHistory((h) => [...h.slice(-(MAX_POINTS - 1)), sample]);
  }, [system.data, gpu.data]);

  return { system, gpu, history };
}
