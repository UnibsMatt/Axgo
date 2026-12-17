import clsx from "clsx";
import { useQuery } from "@tanstack/react-query";
import { Activity, Boxes, Cpu, FolderKanban, LayoutDashboard, PackageOpen, PlayCircle, Settings, Sparkles } from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";

const nav = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/projects", label: "Projects", icon: FolderKanban },
  { to: "/training/new", label: "Train a model", icon: Sparkles },
  { to: "/jobs", label: "Jobs", icon: PlayCircle },
  { to: "/models", label: "Model registry", icon: Boxes },
  { to: "/exports", label: "Export center", icon: PackageOpen },
  { to: "/hardware", label: "Hardware", icon: Cpu },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Layout() {
  const health = useQuery({ queryKey: qk.health, queryFn: api.health, refetchInterval: 15_000, retry: false });
  const ok = health.data?.status === "ok";
  return (
    <div className="flex h-full">
      <aside className="flex w-56 shrink-0 flex-col bg-slate-900 text-slate-300">
        <div className="flex items-center gap-2 px-4 py-4 text-white">
          <Activity className="h-5 w-5 text-indigo-400" />
          <span className="font-semibold">Vision Platform</span>
        </div>
        <nav className="flex-1 space-y-0.5 px-2">
          {nav.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                clsx("flex items-center gap-2.5 rounded-md px-3 py-2 text-sm", isActive ? "bg-slate-800 text-white" : "hover:bg-slate-800/60 hover:text-white")
              }
            >
              <Icon className="h-4 w-4" />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="border-t border-slate-800 px-4 py-3 text-xs">
          <div className="flex items-center gap-2">
            <span className={clsx("h-2 w-2 rounded-full", health.isLoading ? "bg-slate-500" : ok ? "bg-emerald-400" : "bg-rose-500")} />
            {health.isLoading ? "Connecting…" : ok ? `API ${health.data?.version ?? ""}` : "API unreachable"}
          </div>
          {health.data && (
            <div className="mt-1 text-slate-500">
              queue: {health.data.queue} · redis: {health.data.redis}
            </div>
          )}
        </div>
      </aside>
      <main className="min-w-0 flex-1 overflow-auto">
        <div className="mx-auto max-w-[1600px] p-6">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
