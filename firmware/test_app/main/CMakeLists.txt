idf_component_register(SRCS "test_main.c" "test_dsp.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES unity bearing_dsp
                       WHOLE_ARCHIVE)
