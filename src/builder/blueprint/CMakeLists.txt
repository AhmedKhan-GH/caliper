# caliper_builder_blueprint: the blueprint format, version 4 (design/blueprint-format.md).
# It parses a blueprint from TOML or its canonical JSON form, validates it, writes
# it back and applies merge patches to one panel, source or control.
add_library(caliper_builder_blueprint STATIC
    annotation.cpp
    colormaps.cpp
    common.cpp
    control.cpp
    entity.cpp
    json_form.cpp
    layout.cpp
    patch.cpp
    reference.cpp
    blueprint.cpp
    state.cpp
    toml_form.cpp
    validate.cpp
    validate_additions.cpp
    validate_annotations.cpp
    validate_bound_text.cpp
    validate_controls.cpp
    validate_entities.cpp
    validate_history.cpp
    validate_layout.cpp
    validate_operators.cpp
    validate_references.cpp
    validate_states.cpp)
target_include_directories(caliper_builder_blueprint PUBLIC "${CALIPER_BUILDER_INCLUDE_ROOT}")
# The validator holds programs to the sandbox's declaration checks
# (caliper_builder_programs), so that the editor and the hosts share one set
# of limits.
target_link_libraries(caliper_builder_blueprint
    PUBLIC nlohmann_json::nlohmann_json
    PRIVATE tomlplusplus::tomlplusplus caliper_builder_programs caliper_builder_text)
target_compile_features(caliper_builder_blueprint PUBLIC cxx_std_17)
if(NOT MSVC)
    target_compile_options(caliper_builder_blueprint PRIVATE -Wall -Wextra)
endif()

caliper_builder_add_tests(blueprint
    SOURCES
        tests/test_codec.cpp
        tests/test_codec_interactive.cpp
        tests/test_entities_blueprint.cpp
        tests/test_operators_blueprint.cpp
        tests/test_references_blueprint.cpp
        tests/test_history_blueprint.cpp
        tests/test_annotations_blueprint.cpp
        tests/test_patch.cpp
        tests/test_program_blueprint.cpp
        tests/test_schema.cpp
        tests/test_validate.cpp
    LIBS caliper_builder_blueprint)
if(TARGET caliper_builder_blueprint_tests)
    # The tests read their fixtures from tests/fixtures and the schema from a
    # copy in the build folder.
    configure_file(schema/caliper-blueprint-v4.schema.json
        "${CMAKE_CURRENT_BINARY_DIR}/caliper-blueprint-v4.schema.json" COPYONLY)
    target_compile_definitions(caliper_builder_blueprint_tests PRIVATE
        CALIPER_BLUEPRINT_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures"
        CALIPER_BLUEPRINT_SCHEMA="${CMAKE_CURRENT_BINARY_DIR}/caliper-blueprint-v4.schema.json")
endif()
