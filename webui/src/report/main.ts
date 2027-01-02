/// <reference types="vite/client" />
import { mount } from "svelte";
import "@stdlogits/logprob/logprob.css";
import "../lib/style/global.css";
import Report from "./Report.svelte";

const target = document.getElementById("viewer")!;
const data = document.getElementById("report-data")?.textContent;
if (data?.startsWith("{")) {
  try {
    const report = JSON.parse(data);
    if (report.format_version !== 1) throw new Error("Invalid format");
    target.textContent = "";
    mount(Report, { target, props: { report, blind: target.hasAttribute("data-blind") } });
  } catch {
    target.textContent = "This report is incomplete or uses a different format.";
  }
}
