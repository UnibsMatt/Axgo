import { useEffect, useRef, useState } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";
import { apiUrl } from "@/services/api";
import { qk } from "@/services/queryKeys";
import type { Job, MetricPoint, ModelExport, StreamEvent } from "@/types/api";

const EVENT_TYPES = ["job.status", "job.progress", "job.metrics", "job.log", "job.checkpoint", "export.status", "heartbeat"] as const;

/** Apply a server event to the TanStack Query caches. Exported for tests. */
export function applyEventToCache(qc: QueryClient, ev: StreamEvent): void {
  switch (ev.type) {
    case "job.status": {
      const job = ev.data;
      qc.setQueryData<Job>(qk.job(job.id), job);
      qc.invalidateQueries({ queryKey: qk.jobsAll });
      if (job.status === "completed" || job.status === "failed") {
        qc.invalidateQueries({ queryKey: qk.modelsAll });
        qc.invalidateQueries({ queryKey: qk.overview });
        qc.invalidateQueries({ queryKey: qk.jobCheckpoints(job.id) });
      }
      break;
    }
    case "job.progress": {
      qc.setQueryData<Job>(qk.job(ev.data.job_id), (old) => (old ? { ...old, progress: { ...old.progress, ...ev.data.progress } } : old));
      break;
    }
    case "job.metrics": {
      const { job_id, ...point } = ev.data;
      qc.setQueryData<{ history: MetricPoint[] }>(qk.jobMetrics(job_id), (old) => ({
        history: [...(old?.history ?? []), point as MetricPoint],
      }));
      qc.setQueryData<Job>(qk.job(job_id), (old) =>
        old ? { ...old, latest_metrics: { ...old.latest_metrics, ...ev.data.values } } : old,
      );
      break;
    }
    case "job.checkpoint": {
      qc.invalidateQueries({ queryKey: qk.jobCheckpoints(ev.data.job_id) });
      break;
    }
    case "export.status": {
      const exp: ModelExport = ev.data;
      qc.setQueryData<ModelExport>(qk.exportItem(exp.id), exp);
      qc.setQueryData<ModelExport[]>(qk.modelExports(exp.model_id), (old) =>
        old ? (old.some((e) => e.id === exp.id) ? old.map((e) => (e.id === exp.id ? exp : e)) : [exp, ...old]) : old,
      );
      qc.invalidateQueries({ queryKey: qk.model(exp.model_id) });
      break;
    }
    default:
      break;
  }
}

export interface EventStreamOptions {
  jobId?: string;
  topics?: string[];
  enabled?: boolean;
  onEvent?: (ev: StreamEvent) => void;
}

/** Subscribe to /api/v1/events (SSE) with exponential-backoff reconnect. */
export function useEventStream({ jobId, topics, enabled = true, onEvent }: EventStreamOptions = {}) {
  const qc = useQueryClient();
  const [connected, setConnected] = useState(false);
  const handler = useRef(onEvent);
  handler.current = onEvent;
  const topicsKey = (topics ?? []).join(",");

  useEffect(() => {
    if (!enabled || typeof EventSource === "undefined") return;
    let es: EventSource | null = null;
    let retry = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let closed = false;

    const connect = () => {
      es = new EventSource(apiUrl("/events", { job_id: jobId, topics: topicsKey || undefined }));
      es.onopen = () => {
        retry = 0;
        setConnected(true);
      };
      es.onerror = () => {
        setConnected(false);
        es?.close();
        if (closed) return;
        const delay = Math.min(30000, 1000 * 2 ** retry++);
        timer = setTimeout(connect, delay);
      };
      for (const type of EVENT_TYPES) {
        es.addEventListener(type, (msg) => {
          try {
            const ev = { type, data: JSON.parse((msg as MessageEvent).data) } as StreamEvent;
            applyEventToCache(qc, ev);
            handler.current?.(ev);
          } catch {
            /* ignore malformed event */
          }
        });
      }
    };
    connect();
    return () => {
      closed = true;
      if (timer) clearTimeout(timer);
      es?.close();
      setConnected(false);
    };
  }, [enabled, jobId, topicsKey, qc]);

  return { connected };
}
