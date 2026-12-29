import { TemplateWorkspaceModal } from "./TemplateWorkspaceModal";
import type { WritingStyleItem } from "@/types/mote";

interface TemplateDistillModalProps {
  open: boolean;
  writingStyles: WritingStyleItem[];
  hasLlmConfigured: boolean;
  onClose: () => void;
  onSaved: (name: string) => void;
}

/**
 * 保留对外组件名与 props 契约，内部薄封装统一转发给左右对照大工作台 TemplateWorkspaceModal（mode="distill"）。
 */
export function TemplateDistillModal({
  open,
  writingStyles,
  hasLlmConfigured,
  onClose,
  onSaved,
}: TemplateDistillModalProps) {
  return (
    <TemplateWorkspaceModal
      open={open}
      mode="distill"
      writingStyles={writingStyles}
      hasLlmConfigured={hasLlmConfigured}
      onClose={onClose}
      onSaved={(saved) => onSaved(saved.name)}
    />
  );
}
