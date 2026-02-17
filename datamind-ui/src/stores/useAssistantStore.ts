import { create } from "zustand";
import { eventBus, EVENTS } from "../system/eventBus";

export const useAssistantStore = create<any>((set) => {
    eventBus.subscribe(EVENTS.ASSISTANT_TOKEN, (data) => {
        set((s: any) => {
            const msgs = [...s.messages];
            const last = msgs.at(-1);
            if (last?.role === "agent") {
                msgs[msgs.length - 1] = { ...last, content: last.content + data.token };
            } else {
                msgs.push({ role: "agent", content: data.token, agent: data.agent });
            }
            return { messages: msgs };
        });
    });
    eventBus.subscribe(EVENTS.AGENT_STATUS, (agent) =>
        set({ currentAgent: agent })
    );
    eventBus.subscribe(EVENTS.ASSISTANT_DONE, () =>
        set({ isStreaming: false, currentAgent: "" })
    );

    return {
        messages: [],
        isStreaming: false,
        currentAgent: "",
        addMessage: (msg: any) =>
            set((s: any) => ({ messages: [...s.messages, msg] })),
        setStreaming: (v: boolean) => set({ isStreaming: v }),
        clearMessages: () => set({ messages: [] }),
    };
});
