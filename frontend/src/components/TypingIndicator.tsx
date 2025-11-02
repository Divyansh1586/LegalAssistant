const TypingIndicator = () => {
  return (
    <div className="flex justify-start mb-4 animate-in fade-in-0 slide-in-from-bottom-2 duration-300">
      <div className="max-w-[80%] sm:max-w-[70%] rounded-2xl rounded-bl-sm px-4 py-3 bg-chat-assistant-bg border border-border shadow-message">
        <div className="flex items-center gap-1">
          <div className="w-2 h-2 rounded-full bg-muted-foreground animate-bounce [animation-delay:-0.3s]" />
          <div className="w-2 h-2 rounded-full bg-muted-foreground animate-bounce [animation-delay:-0.15s]" />
          <div className="w-2 h-2 rounded-full bg-muted-foreground animate-bounce" />
        </div>
      </div>
    </div>
  );
};

export default TypingIndicator;
