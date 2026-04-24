import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./assets/index.css";
import PhoneDetector from "./PhoneDetector.jsx";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <PhoneDetector />
  </StrictMode>,
);
