"""Registers the optimizer hook and the 28 m window, then runs the unchanged launcher of the earlier runs."""
if __name__ == "__main__":
    import recipe_ctl
    recipe_ctl.register()
    import run_debrispt_ddp
    run_debrispt_ddp.main()
