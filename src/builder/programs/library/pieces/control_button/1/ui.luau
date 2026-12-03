--!strict
-- Library component control_button@1: Sternbild action and pause button row.
-- Renders a full-width button inset by Sternbild row padding, showing disabled
-- reasons or live script action descriptions on hover.

local standalone_clicks: number = 0

local function prop_string(props: { [string]: any }?, key: string, fallback: string): string
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "string" then
        return v
    end
    return fallback
end

local function prop_bool(props: { [string]: any }?, key: string, fallback: boolean): boolean
    if props == nil then
        return fallback
    end
    local v = props[key]
    if type(v) == "boolean" then
        return v
    end
    return fallback
end

local function draw(ctx: UiContext): ()
    if ctx.width <= 1 or ctx.height <= 1 then
        return
    end

    local props = ctx.props
    local has_props = props ~= nil

    local label = prop_string(props, "label", "Action")
    local bind_kind = prop_string(props, "bind_kind", "")
    local bind_name = prop_string(props, "bind_name", "")
    local script_name = prop_string(props, "script", "")
    local disabled = prop_bool(props, "disabled", false)
    local disabled_reason = prop_string(props, "disabled_reason", "")

    local pad = math.round((theme.space_1 + theme.space_2) * 0.5)
    local frame_h = ui.frame_height()
    local y = math.round(math.max(0, (ctx.height - frame_h) * 0.5))
    local widget_x = pad
    local widget_w = math.max(1, ctx.width - 2 * pad)

    ui.set_cursor_pos(widget_x, y)
    local pressed = false
    ui.disabled(disabled, function()
        pressed = ui.button(label .. "###button", widget_w, frame_h)
    end)

    if disabled then
        if disabled_reason ~= "" and ui.item_hovered(true) then
            ui.tooltip(disabled_reason)
        end
        return
    end

    if bind_kind == "action" and ui.item_hovered(false) then
        ui.tooltip(string.format("A click runs the action %s of %s.", bind_name, script_name))
    end

    if not pressed then
        return
    end

    if not has_props or bind_kind == "" then
        standalone_clicks += 1
        return
    end

    if bind_kind == "action" then
        cmd.run("run.action", {
            name = bind_name,
        })
    elseif bind_kind == "run_pause" then
        cmd.run("run.pause", {
            op = bind_name,
        })
    end
end

return {
    draw = draw,
}
