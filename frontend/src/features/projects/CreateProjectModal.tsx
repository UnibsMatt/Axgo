import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button, Field, Input, Modal, Select, Toggle } from "@/components/ui";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { TaskType } from "@/types/api";

const TASKS: { value: TaskType; label: string; hint: string }[] = [
  { value: "classification", label: "Classification", hint: "Assign one or more classes per image" },
  { value: "anomaly", label: "Anomaly detection", hint: "Normal vs anomalous images, optional defect masks (Anomalib)" },
  { value: "segmentation", label: "Segmentation", hint: "Per-pixel class masks (annotation UI planned)" },
];

export function CreateProjectModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [taskType, setTaskType] = useState<TaskType>("classification");
  const [multiLabel, setMultiLabel] = useState(false);

  const create = useMutation({
    mutationFn: () =>
      api.projects.create({ name: name.trim(), description, task_type: taskType, multi_label: taskType === "classification" && multiLabel }),
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: qk.projects });
      toast.success(`Project "${p.name}" created`);
      onClose();
      navigate(`/projects/${p.id}`);
    },
  });

  return (
    <Modal
      open={open}
      onClose={onClose}
      title="New project"
      footer={
        <>
          <Button onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!name.trim()} loading={create.isPending} onClick={() => create.mutate()}>
            Create project
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <Field label="Name">
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. PCB inspection" autoFocus />
        </Field>
        <Field label="Description">
          <Input value={description} onChange={(e) => setDescription(e.target.value)} />
        </Field>
        <Field label="Project type" hint={TASKS.find((t) => t.value === taskType)?.hint}>
          <Select value={taskType} onChange={(e) => setTaskType(e.target.value as TaskType)} aria-label="Project type">
            {TASKS.map((t) => (
              <option key={t.value} value={t.value}>
                {t.label}
              </option>
            ))}
          </Select>
        </Field>
        {taskType === "classification" && (
          <Toggle checked={multiLabel} onChange={setMultiLabel} label="Multi-label (an image may have several classes)" />
        )}
      </div>
    </Modal>
  );
}
