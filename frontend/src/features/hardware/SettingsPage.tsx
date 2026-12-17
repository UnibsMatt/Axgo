import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button, Card, Field, Input, PageHeader } from "@/components/ui";
import { getApiKey, setApiKey } from "@/services/api";
import { toast } from "@/stores/toast";

export function SettingsPage() {
  const qc = useQueryClient();
  const [key, setKey] = useState(getApiKey() ?? "");
  return (
    <div>
      <PageHeader title="Settings" />
      <Card title="API access" className="max-w-xl">
        <Field label="API key" hint="Only needed when the backend sets API_KEY. Stored in this browser's localStorage.">
          <Input type="password" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" />
        </Field>
        <div className="mt-3 flex gap-2">
          <Button
            variant="primary"
            onClick={() => {
              setApiKey(key.trim() || null);
              qc.invalidateQueries();
              toast.success("API key saved");
            }}
          >
            Save
          </Button>
          <Button
            onClick={() => {
              setKey("");
              setApiKey(null);
              qc.invalidateQueries();
            }}
          >
            Clear
          </Button>
        </div>
      </Card>
    </div>
  );
}
