import re
import sys

def main():
    with open(r"c:\Users\MIDHAT\OneDrive\Desktop\TimeTune AI\app.py", "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Add helper functions right after imports (maybe after sanitize_for_json)
    helper_code = """

def is_course_elective(course):
    try:
        return "(ELEC)" in course.getName().upper() or "(ELEC)" in course.getId().upper()
    except:
        return False

def get_elective_theory_group_key(course):
    sid = course.getSection().getId()
    m = re.match(r'^(\d+)', sid)
    if m:
        return m.group(1)
    return sid.split('_')[0].split('-')[0]
"""
    content = content.replace("def sanitize_for_json(obj):", helper_code + "\ndef sanitize_for_json(obj):")

    # 2. Add elective handling to section_lab_courses split
    split_src = """        # Each course respects its section's blocked slots
        for course in data.getCourses():
            sid = course.getSection().getId()
            section_blocked = data.getBlockedSlots(sid)
            assigned_slots.update(section_blocked)
            if course.getCourseType() == 'L' and course.getHoursPerWeek() > 0:
                section_lab_courses.setdefault(sid, []).append(course)"""
                
    split_rep = """        elective_lab_courses = {}
        # Each course respects its section's blocked slots
        for course in data.getCourses():
            sid = course.getSection().getId()
            section_blocked = data.getBlockedSlots(sid)
            assigned_slots.update(section_blocked)
            if course.getCourseType() == 'L' and course.getHoursPerWeek() > 0:
                if is_course_elective(course):
                    elective_lab_courses.setdefault(sid, []).append(course)
                else:
                    section_lab_courses.setdefault(sid, []).append(course)"""
    content = content.replace(split_src, split_rep)

    # 3. Add LAB ELECTIVE processing
    lab_elec_src = """        # Lab courses processing"""
    lab_elec_rep = """        # LAB ELECTIVES processing
        for sid, elec_labs in elective_lab_courses.items():
            if not elec_labs: continue
            max_hours = max(c.getHoursPerWeek() for c in elec_labs)
            hours_placed = 0
            pair_list = _consecutive_same_day_slot_pairs(data)
            rnd.shuffle(pair_list)
            
            for start_slot, next_slot in pair_list:
                if hours_placed >= max_hours: break
                
                all_good = True
                labs_avail = data.getLabRooms()
                if len(labs_avail) < len(elec_labs):
                    continue
                
                used_labs = {
                    cls2.getClassroom().getId()
                    for cls2 in classes
                    if cls2.getSlot() is not None and isinstance(cls2.getSlot(), tuple) and cls2.getClassroom() is not None
                    and (cls2.getSlot()[0].getId() == start_slot.getId() or cls2.getSlot()[1].getId() == next_slot.getId())
                }
                avail_labs = [l for l in labs_avail if l.getId() not in used_labs]
                if len(avail_labs) < len(elec_labs):
                    continue
                    
                selected_instructors = []
                for course in elec_labs:
                    if data.isSlotBlocked(start_slot.getId(), sid, course.getCourseType()) or data.isSlotBlocked(next_slot.getId(), sid, course.getCourseType()):
                        all_good = False; break
                        
                    possible_instructors = [
                        i for i in course.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                        and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
                    ]
                    best_inst = None
                    for inst in possible_instructors:
                        inst_busy = any(
                            cls2.getSlot() is not None and cls2.getInstructor().getId() == inst.getId()
                            and any(s.getId() in (start_slot.getId(), next_slot.getId()) for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                            for cls2 in classes
                        )
                        if inst_busy or inst in selected_instructors: continue
                        best_inst = inst
                        break
                    
                    if not best_inst:
                        all_good = False; break
                    selected_instructors.append(best_inst)
                    
                if all_good:
                    for i, course in enumerate(elec_labs):
                        cls = Class(class_id, course)
                        cls.setSection(Section(sid)) # Keep main section
                        cls.setSlot((start_slot, next_slot))
                        cls.setInstructor(selected_instructors[i])
                        cls.setClassroom(avail_labs[i])
                        classes.append(cls)
                        class_id += 1
                    assigned_slots.add(start_slot.getId())
                    assigned_slots.add(next_slot.getId())
                    hours_placed += 2

        # Lab courses processing"""
    content = content.replace(lab_elec_src, lab_elec_rep)


    # 4. Add THEORY ELECTIVES processing before # THEORY processing
    theory_search = """        # THEORY processing
        section_day_subjects = {}"""
    theory_elec_rep = """        # THEORY ELECTIVES processing
        from collections import defaultdict
        elective_theory_courses = [c for c in data.getCourses() if c.getCourseType() not in ['L', 'TUT'] and is_course_elective(c)]
        elective_theory_groups = defaultdict(list)
        for c in elective_theory_courses:
            grp_key = get_elective_theory_group_key(c)
            elective_theory_groups[grp_key].append(c)

        section_day_counts = {}
        for grp_key, block_courses in elective_theory_groups.items():
            if not block_courses: continue
            max_hours = max(c.getHoursPerWeek() for c in block_courses)
            hours_remaining = max_hours
            attempts = 0
            MAX_ATTEMPTS = THEORY_INIT_MAX_ATTEMPTS
            
            slot_base = list(sorted(data.getSlots(), key=lambda s: s.getIndex()))
            
            while hours_remaining > 0 and attempts < MAX_ATTEMPTS:
                attempts += 1
                slot_scan = slot_base[:]
                rnd.shuffle(slot_scan)
                
                for s1 in slot_scan:
                    s_day = s1.getId()[:-1]
                    all_good = True
                    selected_instructors = []
                    
                    for course in block_courses:
                        sid = course.getSection().getId()
                        fixed_prefixes = Section.fixed_days.get(sid)
                        if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
                            all_good = False; break
                        if s1.getId() in data.getBlockedSlots(sid):
                            all_good = False; break
                        if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
                            all_good = False; break
                        if _has_adjacent_same_course(classes, course.getId(), sid, s1):
                            all_good = False; break
                        
                        section_day_counts.setdefault(sid, {})
                        if section_day_counts[sid].get(s_day, 0) >= 6:
                            all_good = False; break
                    
                    if not all_good: continue
                    
                    day_prefix = s1.getId()[:-1]
                    combined_rooms = data.getClassrooms() + data.getLabRooms()
                    used_rooms = {
                        cls2.getClassroom().getId()
                        for cls2 in classes
                        if cls2.getSlot() is not None and cls2.getClassroom() is not None
                        and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                    }
                    avail_rooms = [r for r in combined_rooms if day_prefix in room_day_prefix(r) and r.getId() not in used_rooms]
                    if len(avail_rooms) < len(block_courses):
                        continue
                        
                    room_assignments = []
                    for i, course in enumerate(block_courses):
                        sid = course.getSection().getId()
                        possible_instructors = [
                            inst for inst in course.getInstructors()
                            if not data.isInstructorUnavailable(inst.getId(), s1.getId())
                        ]
                        
                        best_inst = None
                        for inst in possible_instructors:
                            inst_busy = any(
                                cls2.getSlot() is not None and cls2.getInstructor().getId() == inst.getId()
                                and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                                for cls2 in classes
                            )
                            if inst_busy or inst in selected_instructors:
                                continue
                            if is_slot_assignable(classes, sid, inst.getId(), s1, max_section_daily=8, max_faculty_daily=7):
                                best_inst = inst
                                break
                                
                        if not best_inst:
                            all_good = False
                            break
                        selected_instructors.append(best_inst)
                        room_assignments.append(avail_rooms[i])
                        
                    if not all_good:
                        continue
                        
                    for i, course in enumerate(block_courses):
                        cls = Class(class_id, course)
                        cls.setSection(course.getSection())
                        cls.setSlot(s1)
                        cls.setInstructor(selected_instructors[i])
                        cls.setClassroom(room_assignments[i])
                        
                        sid = course.getSection().getId()
                        assigned_slots.add(s1.getId())
                        section_day_counts[sid][s_day] = section_day_counts[sid].get(s_day, 0) + 1
                        classes.append(cls)
                        class_id += 1
                        
                    hours_remaining -= 1
                    break

        # THEORY processing
        section_day_subjects = {}"""
    content = content.replace(theory_search, theory_elec_rep)


    # 5. Skip electives in regular theory loop
    theory_loop_src = """        for course in data.getCourses():
            if course.getCourseType() in ['L', 'TUT']:
                continue"""
    theory_loop_rep = """        for course in data.getCourses():
            if course.getCourseType() in ['L', 'TUT'] or is_course_elective(course):
                continue"""
    content = content.replace(theory_loop_src, theory_loop_rep)


    # 6. Update clash calculation
    clash_src = """                if any(x is not None and y is not None and x == y for x in s1 for y in s2):
                    if c1.getInstructor() == c2.getInstructor() or c1.getClassroom() == c2.getClassroom() or c1.getSection() == c2.getSection():
                        clashes += 1"""
    clash_rep = """                if any(x is not None and y is not None and x == y for x in s1 for y in s2):
                    if c1.getInstructor() == c2.getInstructor():
                        clashes += 1
                    elif c1.getClassroom() == c2.getClassroom():
                        clashes += 1
                    elif c1.getSection() == c2.getSection():
                        if is_course_elective(c1.getCourse()) and is_course_elective(c2.getCourse()):
                            pass
                        else:
                            clashes += 1"""
    content = content.replace(clash_src, clash_rep)

    with open(r"c:\Users\MIDHAT\OneDrive\Desktop\TimeTune AI\app.py", "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == "__main__":
    main()
